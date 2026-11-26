//! The five axis types of the schema, with their flow bins.

use std::collections::HashSet;

use crate::error::{invalid, join, Result};
use crate::metadata::{check_metadata, check_writer_info, Metadata, MetadataValue, WriterInfo};

/// One axis: its type with that type's bins and flags, and its own `metadata` and `writer_info`.
#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    pub kind: AxisKind,
    pub metadata: Metadata,
    pub writer_info: WriterInfo,
}

/// The axis types of `uhi_schema` 1.
///
/// Along each axis the storage holds, in order: the underflow bin (when there is one), the bins, the overflow bin
/// (when there is one). A category axis's `flow` bin is at the overflow position; a boolean axis has two bins
/// (false, true) and no flow.
#[derive(Debug, Clone, PartialEq)]
pub enum AxisKind {
    /// `"regular"`: `bins` equal bins from `lower` to `upper`.
    Regular { bins: usize, lower: f64, upper: f64, underflow: bool, overflow: bool, circular: bool },
    /// `"variable"`: the bins between consecutive `edges`.
    Variable { edges: Vec<f64>, underflow: bool, overflow: bool, circular: bool },
    /// `"category_str"`: one bin per string, in order.
    CategoryStr { categories: Vec<String>, flow: bool },
    /// `"category_int"`: one bin per integer, in the order given (not sorted).
    CategoryInt { categories: Vec<i64>, flow: bool },
    /// `"boolean"`: false, then true.
    Boolean,
}

impl Axis {
    /// An axis of this kind, with no metadata.
    pub fn new(kind: AxisKind) -> Self {
        Axis { kind, metadata: Metadata::new(), writer_info: WriterInfo::new() }
    }

    /// `bins` equal bins from `lower` to `upper`, with underflow and overflow, not circular (boost-histogram's
    /// defaults).
    pub fn regular(bins: usize, lower: f64, upper: f64) -> Self {
        Axis::new(AxisKind::Regular { bins, lower, upper, underflow: true, overflow: true, circular: false })
    }

    /// boost-histogram's `Integer` axis (hist's `hist.axis.Integer`): one bin per integer from `lower` to `upper - 1`,
    /// with underflow and overflow, not circular. In UHI it is a regular axis of `upper - lower` bins whose
    /// `writer_info` marks it (`{"boost-histogram": {"orig_type": "Integer"}}`), and whose bounds are written as JSON
    /// integers, as boost-histogram writes and reads them (see [`Axis::integer_bounds`]). `upper <= lower` gives an
    /// axis without bins, which `Histogram::new` refuses.
    pub fn integer(lower: i32, upper: i32) -> Self {
        let bins = (i64::from(upper) - i64::from(lower)).max(0) as usize;
        let mut axis = Axis::regular(bins, f64::from(lower), f64::from(upper));
        axis.writer_info.insert("boost-histogram".into(), [("orig_type".to_string(), MetadataValue::from("Integer"))].into());
        axis
    }

    /// The bounds of a regular axis that boost-histogram wrote as an `Integer` axis, as the integers they are: when
    /// `writer_info` holds `{"boost-histogram": {"orig_type": "Integer"}}`, `lower` and `upper` are whole numbers of
    /// at most 2^53 in size (so the `f64` holds them exactly) and `bins` is `upper - lower`, which boost-histogram
    /// checks before it builds the axis. The JSON and zip writers write these two
    /// as JSON integers (`0`, not `0.0`), since boost-histogram's reader passes them to `axis.Integer`, which
    /// refuses floats; any other regular axis's bounds are written as floats.
    pub fn integer_bounds(&self) -> Option<(i64, i64)> {
        let AxisKind::Regular { bins, lower, upper, .. } = self.kind else { return None };
        let marked = self.writer_info.get("boost-histogram").and_then(|m| m.get("orig_type")).and_then(MetadataValue::as_str) == Some("Integer");
        const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
        let whole = |x: f64| x.fract() == 0.0 && x.abs() <= EXACT;
        let (l, u) = (lower as i64, upper as i64);
        (marked && whole(lower) && whole(upper) && u.checked_sub(l) == Some(bins as i64)).then_some((l, u))
    }

    /// The bins between consecutive `edges`, with underflow and overflow, not circular.
    pub fn variable(edges: impl Into<Vec<f64>>) -> Self {
        Axis::new(AxisKind::Variable { edges: edges.into(), underflow: true, overflow: true, circular: false })
    }

    /// One bin per string, with the flow bin.
    pub fn category_str<S: Into<String>>(categories: impl IntoIterator<Item = S>) -> Self {
        Axis::new(AxisKind::CategoryStr { categories: categories.into_iter().map(Into::into).collect(), flow: true })
    }

    /// One bin per integer, with the flow bin.
    pub fn category_int(categories: impl Into<Vec<i64>>) -> Self {
        Axis::new(AxisKind::CategoryInt { categories: categories.into(), flow: true })
    }

    /// A false and a true bin.
    pub fn boolean() -> Self {
        Axis::new(AxisKind::Boolean)
    }

    /// This axis with `metadata[key] = value`: hist reads `name` and `label`.
    pub fn with_metadata(mut self, key: &str, value: impl Into<MetadataValue>) -> Self {
        self.metadata.insert(key.to_string(), value.into());
        self
    }

    /// The bins between the flow bins: `bins` of a regular axis, one fewer than the edges of a variable one, the
    /// categories, 2 for a boolean axis.
    pub fn bins(&self) -> usize {
        match &self.kind {
            AxisKind::Regular { bins, .. } => *bins,
            AxisKind::Variable { edges, .. } => edges.len().saturating_sub(1),
            AxisKind::CategoryStr { categories, .. } => categories.len(),
            AxisKind::CategoryInt { categories, .. } => categories.len(),
            AxisKind::Boolean => 2,
        }
    }

    /// Whether the storage holds an underflow bin before the bins (only regular and variable axes can).
    pub fn underflow(&self) -> bool {
        match &self.kind {
            AxisKind::Regular { underflow, .. } | AxisKind::Variable { underflow, .. } => *underflow,
            _ => false,
        }
    }

    /// Whether the storage holds a bin after the bins: the overflow bin, or a category axis's flow bin.
    pub fn overflow(&self) -> bool {
        match &self.kind {
            AxisKind::Regular { overflow, .. } | AxisKind::Variable { overflow, .. } => *overflow,
            AxisKind::CategoryStr { flow, .. } | AxisKind::CategoryInt { flow, .. } => *flow,
            AxisKind::Boolean => false,
        }
    }

    /// The length of the storage along this axis: the bins and the flow bins it has.
    pub fn extent(&self) -> usize {
        self.bins().saturating_add(self.underflow() as usize + self.overflow() as usize)
    }

    /// The `bins + 1` edges of a regular or variable axis (`None` for the others). A regular axis's edge `i` is
    /// `(1 - z) * lower + z * upper` with `z = i / bins`, as boost-histogram computes it (`[lower]` without bins);
    /// an Integer axis's (see [`Axis::integer_bounds`]) is `lower + i`, as boost-histogram's Integer axis gives it.
    pub fn edges(&self) -> Option<Vec<f64>> {
        if let (Some((lower, _)), AxisKind::Regular { bins, .. }) = (self.integer_bounds(), &self.kind) {
            return Some((0..=*bins as i64).map(|i| (lower + i) as f64).collect());
        }
        match &self.kind {
            AxisKind::Regular { bins: 0, lower, .. } => Some(vec![*lower]),
            AxisKind::Regular { bins, lower, upper, .. } => Some(
                (0..=*bins)
                    .map(|i| {
                        let z = i as f64 / *bins as f64;
                        (1.0 - z) * lower + z * upper
                    })
                    .collect(),
            ),
            AxisKind::Variable { edges, .. } => Some(edges.clone()),
            _ => None,
        }
    }

    /// The schema's `type` of this axis.
    pub fn type_name(&self) -> &'static str {
        match &self.kind {
            AxisKind::Regular { .. } => "regular",
            AxisKind::Variable { .. } => "variable",
            AxisKind::CategoryStr { .. } => "category_str",
            AxisKind::CategoryInt { .. } => "category_int",
            AxisKind::Boolean => "boolean",
        }
    }

    /// Checks what the schema and boost-histogram require of an axis: a regular axis has finite and different
    /// `lower` and `upper` (`upper < lower` is allowed, as boost-histogram allows it); a variable axis has at
    /// least two edges, finite and increasing; categories are unique; metadata keys are not empty.
    pub fn validate(&self, at: &str) -> Result<()> {
        match &self.kind {
            AxisKind::Regular { lower, upper, .. } => {
                if !lower.is_finite() || !upper.is_finite() {
                    return Err(invalid(at, format!("a regular axis from {lower} to {upper} is not finite")));
                }
                if lower == upper {
                    return Err(invalid(at, format!("a regular axis from {lower} to {upper} has zero width")));
                }
            }
            AxisKind::Variable { edges, .. } => {
                let at = join(at, "edges");
                if edges.len() < 2 {
                    return Err(invalid(at, format!("a variable axis needs at least two edges, not {}", edges.len())));
                }
                if let Some(k) = edges.iter().position(|e| !e.is_finite()) {
                    return Err(invalid(at, format!("edge {k} is {}, not finite", edges[k])));
                }
                if let Some(k) = edges.windows(2).position(|w| w[0] >= w[1]) {
                    return Err(invalid(
                        at,
                        format!("the edges must increase, but edge {k} is {} and edge {} is {}", edges[k], k + 1, edges[k + 1]),
                    ));
                }
            }
            AxisKind::CategoryStr { categories, .. } => {
                let mut seen = HashSet::new();
                if let Some(c) = categories.iter().find(|c| !seen.insert(c.as_str())) {
                    return Err(invalid(join(at, "categories"), format!("the category {c:?} is given twice")));
                }
            }
            AxisKind::CategoryInt { categories, .. } => {
                let mut seen = HashSet::new();
                if let Some(c) = categories.iter().find(|c| !seen.insert(**c)) {
                    return Err(invalid(join(at, "categories"), format!("the category {c} is given twice")));
                }
            }
            AxisKind::Boolean => {}
        }
        check_metadata(&self.metadata, &join(at, "metadata"))?;
        check_writer_info(&self.writer_info, &join(at, "writer_info"))
    }
}
