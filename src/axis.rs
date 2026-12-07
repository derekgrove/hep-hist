//! The five axis types of the schema, with their flow bins.

use std::collections::HashSet;

use crate::error::{invalid, join, Result};
use crate::histogram::MAX_CELLS;
use crate::metadata::{
    check_metadata, check_writer_info, f64_eq_bits, metadata_eq_bits, slice_f64_eq_bits,
    writer_info_eq_bits, Metadata, MetadataValue, WriterInfo,
};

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
    Regular {
        bins: usize,
        lower: f64,
        upper: f64,
        underflow: bool,
        overflow: bool,
        circular: bool,
    },
    /// `"variable"`: the bins between consecutive `edges`.
    Variable {
        edges: Vec<f64>,
        underflow: bool,
        overflow: bool,
        circular: bool,
    },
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
        Axis {
            kind,
            metadata: Metadata::new(),
            writer_info: WriterInfo::new(),
        }
    }

    /// `bins` equal bins from `lower` to `upper`, with underflow and overflow, not circular (boost-histogram's
    /// defaults).
    pub fn regular(bins: usize, lower: f64, upper: f64) -> Self {
        Axis::new(AxisKind::Regular {
            bins,
            lower,
            upper,
            underflow: true,
            overflow: true,
            circular: false,
        })
    }

    /// boost-histogram's `Integer` axis (hist's `hist.axis.Integer`): one bin per integer from `lower` to `upper - 1`,
    /// with underflow and overflow, not circular. In UHI it is a regular axis of `upper - lower` bins whose
    /// `writer_info` marks it (`{"boost-histogram": {"orig_type": "Integer"}}`), and whose bounds are written as JSON
    /// integers, as boost-histogram writes and reads them (see [`Axis::integer_bounds`]). `upper == lower` gives a
    /// valid zero-bin `Integer` axis (as boost-histogram allows, e.g. for growing axes); `upper < lower` gives an
    /// invalid zero-bin axis which [`Axis::validate`] and [`Histogram::new`](crate::Histogram::new) refuse.
    pub fn integer(lower: i32, upper: i32) -> Self {
        let bins = (i64::from(upper) - i64::from(lower)).max(0) as usize;
        let mut axis = Axis::regular(bins, f64::from(lower), f64::from(upper));
        axis.writer_info.insert(
            "boost-histogram".into(),
            [("orig_type".to_string(), MetadataValue::from("Integer"))].into(),
        );
        axis
    }

    /// The bounds of a regular axis that boost-histogram wrote as an `Integer` axis, as the integers they are: when
    /// `writer_info` holds `{"boost-histogram": {"orig_type": "Integer"}}`, `lower` and `upper` are whole numbers of
    /// at most 2^53 in size (so the `f64` holds them exactly) and `bins` is `upper - lower`, which boost-histogram
    /// checks before it builds the axis. The JSON and zip writers write these two
    /// as JSON integers (`0`, not `0.0`), since boost-histogram's reader passes them to `axis.Integer`, which
    /// refuses floats; any other regular axis's bounds are written as floats.
    pub fn integer_bounds(&self) -> Option<(i64, i64)> {
        let AxisKind::Regular {
            bins, lower, upper, ..
        } = self.kind
        else {
            return None;
        };
        let marked = self
            .writer_info
            .get("boost-histogram")
            .and_then(|m| m.get("orig_type"))
            .and_then(MetadataValue::as_str)
            == Some("Integer");
        const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
        let whole = |x: f64| x.fract() == 0.0 && x.abs() <= EXACT;
        let (l, u) = (lower as i64, upper as i64);
        (marked
            && whole(lower)
            && whole(upper)
            && u.checked_sub(l).and_then(|d| usize::try_from(d).ok()) == Some(bins))
        .then_some((l, u))
    }

    /// The bins between consecutive `edges`, with underflow and overflow, not circular.
    pub fn variable(edges: impl Into<Vec<f64>>) -> Self {
        Axis::new(AxisKind::Variable {
            edges: edges.into(),
            underflow: true,
            overflow: true,
            circular: false,
        })
    }

    /// One bin per string, with the flow bin.
    pub fn category_str<S: Into<String>>(categories: impl IntoIterator<Item = S>) -> Self {
        Axis::new(AxisKind::CategoryStr {
            categories: categories.into_iter().map(Into::into).collect(),
            flow: true,
        })
    }

    /// One bin per integer, with the flow bin.
    pub fn category_int(categories: impl Into<Vec<i64>>) -> Self {
        Axis::new(AxisKind::CategoryInt {
            categories: categories.into(),
            flow: true,
        })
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

    /// This axis with `writer_info[library][key] = value`.
    pub fn with_writer_info(
        mut self,
        library: &str,
        key: &str,
        value: impl Into<MetadataValue>,
    ) -> Self {
        self.writer_info
            .entry(library.to_string())
            .or_default()
            .insert(key.to_string(), value.into());
        self
    }

    /// Sets `underflow` on a regular or variable axis; no-op on other axis kinds.
    pub fn with_underflow(mut self, underflow: bool) -> Self {
        match &mut self.kind {
            AxisKind::Regular { underflow: u, .. } | AxisKind::Variable { underflow: u, .. } => {
                *u = underflow
            }
            _ => {}
        }
        self
    }

    /// Sets `overflow` on a regular or variable axis, or `flow` on a category axis; no-op on boolean.
    pub fn with_overflow(mut self, overflow: bool) -> Self {
        match &mut self.kind {
            AxisKind::Regular { overflow: o, .. } | AxisKind::Variable { overflow: o, .. } => {
                *o = overflow
            }
            AxisKind::CategoryStr { flow, .. } | AxisKind::CategoryInt { flow, .. } => {
                *flow = overflow
            }
            AxisKind::Boolean => {}
        }
        self
    }

    /// Sets both `underflow` and `overflow` on a regular or variable axis, or `flow` on a category axis; no-op on
    /// boolean.
    pub fn with_flow(mut self, flow: bool) -> Self {
        match &mut self.kind {
            AxisKind::Regular {
                underflow,
                overflow,
                ..
            }
            | AxisKind::Variable {
                underflow,
                overflow,
                ..
            } => {
                *underflow = flow;
                *overflow = flow;
            }
            AxisKind::CategoryStr { flow: f, .. } | AxisKind::CategoryInt { flow: f, .. } => {
                *f = flow
            }
            AxisKind::Boolean => {}
        }
        self
    }

    /// Disables all flow bins on this axis (shorthand for `self.with_flow(false)`).
    pub fn without_flow(self) -> Self {
        self.with_flow(false)
    }

    /// Sets `circular` on a regular or variable axis; no-op on other axis kinds.
    pub fn with_circular(mut self, circular: bool) -> Self {
        match &mut self.kind {
            AxisKind::Regular { circular: c, .. } | AxisKind::Variable { circular: c, .. } => {
                *c = circular
            }
            _ => {}
        }
        self
    }

    /// The `metadata["name"]` string, if present.
    pub fn name(&self) -> Option<&str> {
        self.metadata.get("name").and_then(MetadataValue::as_str)
    }

    /// The `metadata["label"]` string, if present.
    pub fn label(&self) -> Option<&str> {
        self.metadata.get("label").and_then(MetadataValue::as_str)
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
            AxisKind::Regular { underflow, .. } | AxisKind::Variable { underflow, .. } => {
                *underflow
            }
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

    /// Whether this axis wraps values circularly (only regular and variable axes can).
    pub fn circular(&self) -> bool {
        matches!(
            self.kind,
            AxisKind::Regular { circular: true, .. } | AxisKind::Variable { circular: true, .. }
        )
    }

    /// The length of the storage along this axis: the bins and the flow bins it has.
    pub fn extent(&self) -> usize {
        self.bins()
            .saturating_add(self.underflow() as usize + self.overflow() as usize)
    }

    /// Checked `bins + underflow + overflow`, or `None` if it overflows `usize`.
    pub(crate) fn checked_extent(&self) -> Option<usize> {
        self.bins()
            .checked_add(self.underflow() as usize + self.overflow() as usize)
    }

    /// The `bins + 1` edges of a regular or variable axis (`None` for the others). A regular axis's edge `i` is
    /// `(1 - z) * lower + z * upper` with `z = i / bins`, as boost-histogram computes it (`[lower]` without bins);
    /// an Integer axis's (see [`Axis::integer_bounds`]) is `lower + i`, as boost-histogram's Integer axis gives it.
    pub fn edges(&self) -> Option<Vec<f64>> {
        if let (Some((lower, _)), AxisKind::Regular { bins, .. }) =
            (self.integer_bounds(), &self.kind)
        {
            return Some((0..=*bins).map(|i| (lower + i as i64) as f64).collect());
        }
        match &self.kind {
            AxisKind::Regular { bins: 0, lower, .. } => Some(vec![*lower]),
            AxisKind::Regular {
                bins, lower, upper, ..
            } => Some(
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

    /// The bin midpoints of a regular or variable axis (`None` for the others).
    pub fn centers(&self) -> Option<Vec<f64>> {
        match &self.kind {
            AxisKind::Regular { bins: 0, .. } => Some(Vec::new()),
            AxisKind::Regular {
                bins, lower, upper, ..
            } => Some(
                (0..*bins)
                    .map(|i| {
                        let z = (i as f64 + 0.5) / *bins as f64;
                        (1.0 - z) * lower + z * upper
                    })
                    .collect(),
            ),
            AxisKind::Variable { edges, .. } => {
                Some(edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect())
            }
            _ => None,
        }
    }

    /// The bin widths (`edge[i + 1] - edge[i]`) of a regular or variable axis (`None` for the others); negative for
    /// a reversed regular axis, matching boost-histogram.
    pub fn widths(&self) -> Option<Vec<f64>> {
        match &self.kind {
            AxisKind::Regular { .. } => self
                .edges()
                .map(|e| e.windows(2).map(|w| w[1] - w[0]).collect()),
            AxisKind::Variable { edges, .. } => {
                Some(edges.windows(2).map(|w| w[1] - w[0]).collect())
            }
            _ => None,
        }
    }

    /// The string categories, if this is a `category_str` axis.
    pub fn categories_str(&self) -> Option<&[String]> {
        match &self.kind {
            AxisKind::CategoryStr { categories, .. } => Some(categories),
            _ => None,
        }
    }

    /// The integer categories, if this is a `category_int` axis.
    pub fn categories_int(&self) -> Option<&[i64]> {
        match &self.kind {
            AxisKind::CategoryInt { categories, .. } => Some(categories),
            _ => None,
        }
    }

    /// The bin index of a floating-point `value` on a regular or variable axis (`None` on other axis kinds, or when
    /// `value` falls in a flow bin that is excluded or absent). With `flow`, `0` is the underflow bin when present
    /// and indices can be passed directly to [`Histogram::position`](crate::Histogram::position).
    pub fn index_f64(&self, value: f64, flow: bool) -> Option<usize> {
        match &self.kind {
            AxisKind::Regular {
                bins,
                lower,
                upper,
                underflow,
                overflow,
                circular,
            } => {
                if !lower.is_finite() || !upper.is_finite() {
                    return None;
                }
                let under = || (flow && *underflow).then_some(0);
                let over = || (flow && *overflow).then_some(*underflow as usize + *bins);
                let bin = |i: usize| Some(i + if flow { *underflow as usize } else { 0 });
                if *bins == 0 {
                    return if value.is_nan() {
                        over()
                    } else if value < *lower {
                        under()
                    } else {
                        over()
                    };
                }
                if value.is_nan() {
                    return over();
                }
                if lower == upper {
                    return if value < *lower { under() } else { over() };
                }
                if *circular {
                    if !value.is_finite() {
                        return over();
                    }
                    let span = upper - lower;
                    let frac = if span.is_finite() {
                        (value - lower) / span
                    } else {
                        (value * 0.5 - lower * 0.5) / (upper * 0.5 - lower * 0.5)
                    };
                    let z = frac.rem_euclid(1.0);
                    if !z.is_finite() {
                        return over();
                    }
                    let idx = ((z * *bins as f64).floor() as usize).min(*bins - 1);
                    return bin(idx);
                }
                if lower < upper {
                    if value < *lower {
                        return under();
                    }
                    if value >= *upper {
                        return over();
                    }
                    let span = upper - lower;
                    let frac = if span.is_finite() {
                        (value - lower) / span
                    } else {
                        (value * 0.5 - lower * 0.5) / (upper * 0.5 - lower * 0.5)
                    };
                    let idx = ((frac * *bins as f64).floor() as usize).min(*bins - 1);
                    bin(idx)
                } else {
                    if value > *lower {
                        return under();
                    }
                    if value <= *upper {
                        return over();
                    }
                    let span = lower - upper;
                    let frac = if span.is_finite() {
                        (lower - value) / span
                    } else {
                        (lower * 0.5 - value * 0.5) / (lower * 0.5 - upper * 0.5)
                    };
                    let idx = ((frac * *bins as f64).floor() as usize).min(*bins - 1);
                    bin(idx)
                }
            }
            AxisKind::Variable {
                edges,
                underflow,
                overflow,
                circular,
            } => {
                if edges.len() < 2 {
                    return None;
                }
                let bins = edges.len() - 1;
                let lower = edges[0];
                let upper = edges[bins];
                if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                    return None;
                }
                let under = || (flow && *underflow).then_some(0);
                let over = || (flow && *overflow).then_some(*underflow as usize + bins);
                let bin = |i: usize| Some(i + if flow { *underflow as usize } else { 0 });
                if value.is_nan() {
                    return over();
                }
                if *circular {
                    if !value.is_finite() {
                        return over();
                    }
                    let v = if value >= lower && value < upper {
                        value
                    } else {
                        let span = upper - lower;
                        let mut wrapped = (value - lower).rem_euclid(span) + lower;
                        if !wrapped.is_finite() {
                            return over();
                        }
                        if wrapped >= upper || wrapped < lower {
                            wrapped = lower;
                        }
                        wrapped
                    };
                    let idx = edges
                        .partition_point(|&e| e <= v)
                        .saturating_sub(1)
                        .min(bins - 1);
                    return bin(idx);
                }
                if value < lower {
                    return under();
                }
                if value >= upper {
                    return over();
                }
                let idx = edges
                    .partition_point(|&e| e <= value)
                    .saturating_sub(1)
                    .min(bins - 1);
                bin(idx)
            }
            _ => None,
        }
    }

    /// The bin index of a string `value` on a `category_str` axis (`None` on other axis kinds, or when `value` is
    /// absent and the flow bin is excluded or disabled).
    pub fn index_str(&self, value: &str, flow: bool) -> Option<usize> {
        let AxisKind::CategoryStr {
            categories,
            flow: has_flow,
        } = &self.kind
        else {
            return None;
        };
        categories
            .iter()
            .position(|c| c == value)
            .or_else(|| (flow && *has_flow).then_some(categories.len()))
    }

    /// The bin index of an integer `value` on a `category_int` axis or a boost-histogram `Integer` axis (see
    /// [`Axis::integer_bounds`]); `None` on other axis kinds, or when `value` falls in a flow bin that is excluded
    /// or absent.
    pub fn index_int(&self, value: i64, flow: bool) -> Option<usize> {
        match &self.kind {
            AxisKind::CategoryInt {
                categories,
                flow: has_flow,
            } => categories
                .iter()
                .position(|&c| c == value)
                .or_else(|| (flow && *has_flow).then_some(categories.len())),
            AxisKind::Regular {
                bins,
                underflow,
                overflow,
                circular,
                ..
            } => {
                let (lower, upper) = self.integer_bounds()?;
                let under = || (flow && *underflow).then_some(0);
                let over = || (flow && *overflow).then_some(*underflow as usize + *bins);
                let bin = |i: usize| Some(i + if flow { *underflow as usize } else { 0 });
                if *bins == 0 {
                    return if value < lower { under() } else { over() };
                }
                if *circular {
                    let span = i128::from(upper) - i128::from(lower);
                    let idx = (i128::from(value) - i128::from(lower)).rem_euclid(span) as usize;
                    return bin(idx);
                }
                if value < lower {
                    under()
                } else if value >= upper {
                    over()
                } else {
                    bin((i128::from(value) - i128::from(lower)) as usize)
                }
            }
            _ => None,
        }
    }

    /// The bin index of a boolean `value` on a `boolean` axis (`false` -> `0`, `true` -> `1`); `None` on other axis
    /// kinds.
    pub fn index_bool(&self, value: bool, _flow: bool) -> Option<usize> {
        matches!(self.kind, AxisKind::Boolean).then_some(usize::from(value))
    }

    /// Bit-exact equality of kind, `metadata`, and `writer_info`: all `NaN` floats compare equal and non-NaN floats
    /// are compared by `to_bits()`.
    pub fn eq_bits(&self, other: &Self) -> bool {
        let kind_eq = match (&self.kind, &other.kind) {
            (
                AxisKind::Regular {
                    bins: b1,
                    lower: l1,
                    upper: u1,
                    underflow: uf1,
                    overflow: of1,
                    circular: c1,
                },
                AxisKind::Regular {
                    bins: b2,
                    lower: l2,
                    upper: u2,
                    underflow: uf2,
                    overflow: of2,
                    circular: c2,
                },
            ) => {
                b1 == b2
                    && f64_eq_bits(*l1, *l2)
                    && f64_eq_bits(*u1, *u2)
                    && uf1 == uf2
                    && of1 == of2
                    && c1 == c2
            }
            (
                AxisKind::Variable {
                    edges: e1,
                    underflow: uf1,
                    overflow: of1,
                    circular: c1,
                },
                AxisKind::Variable {
                    edges: e2,
                    underflow: uf2,
                    overflow: of2,
                    circular: c2,
                },
            ) => slice_f64_eq_bits(e1, e2) && uf1 == uf2 && of1 == of2 && c1 == c2,
            (
                AxisKind::CategoryStr {
                    categories: c1,
                    flow: f1,
                },
                AxisKind::CategoryStr {
                    categories: c2,
                    flow: f2,
                },
            ) => c1 == c2 && f1 == f2,
            (
                AxisKind::CategoryInt {
                    categories: c1,
                    flow: f1,
                },
                AxisKind::CategoryInt {
                    categories: c2,
                    flow: f2,
                },
            ) => c1 == c2 && f1 == f2,
            (AxisKind::Boolean, AxisKind::Boolean) => true,
            _ => false,
        };
        kind_eq
            && metadata_eq_bits(&self.metadata, &other.metadata)
            && writer_info_eq_bits(&self.writer_info, &other.writer_info)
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

    /// Checks what the schema and boost-histogram require of an axis: a regular axis has finite `lower` and `upper`,
    /// with `lower != upper` when `bins > 0` (`upper < lower` is allowed, as boost-histogram allows it) and `bins == 0`
    /// allowed only for a boost-histogram `Integer` axis with `lower == upper` (see [`Axis::integer_bounds`]); a
    /// variable axis has at least two edges, finite and strictly increasing; categories are unique; every axis's extent
    /// (flow bins included) is at most [`MAX_CELLS`]; metadata keys are not empty.
    pub fn validate(&self, at: &str) -> Result<()> {
        match &self.kind {
            AxisKind::Regular {
                bins, lower, upper, ..
            } => {
                if !lower.is_finite() || !upper.is_finite() {
                    return Err(invalid(
                        at,
                        format!("a regular axis from {lower} to {upper} is not finite"),
                    ));
                }
                if *bins == 0 {
                    if self.integer_bounds().is_none() {
                        return Err(invalid(
                            at,
                            format!("a regular axis from {lower} to {upper} has no bins"),
                        ));
                    }
                } else if lower == upper {
                    return Err(invalid(
                        at,
                        format!("a regular axis from {lower} to {upper} has zero width"),
                    ));
                }
            }
            AxisKind::Variable { edges, .. } => {
                let at = join(at, "edges");
                if edges.len() < 2 {
                    return Err(invalid(
                        at,
                        format!(
                            "a variable axis needs at least two edges, not {}",
                            edges.len()
                        ),
                    ));
                }
                if let Some(k) = edges.iter().position(|e| !e.is_finite()) {
                    return Err(invalid(at, format!("edge {k} is {}, not finite", edges[k])));
                }
                if let Some(k) = edges.windows(2).position(|w| w[0] >= w[1]) {
                    return Err(invalid(
                        at,
                        format!(
                            "the edges must increase, but edge {k} is {} and edge {} is {}",
                            edges[k],
                            k + 1,
                            edges[k + 1]
                        ),
                    ));
                }
            }
            AxisKind::CategoryStr { categories, .. } => {
                let mut seen = HashSet::new();
                if let Some(c) = categories.iter().find(|c| !seen.insert(c.as_str())) {
                    return Err(invalid(
                        join(at, "categories"),
                        format!("the category {c:?} is given twice"),
                    ));
                }
            }
            AxisKind::CategoryInt { categories, .. } => {
                let mut seen = HashSet::new();
                if let Some(c) = categories.iter().find(|c| !seen.insert(**c)) {
                    return Err(invalid(
                        join(at, "categories"),
                        format!("the category {c} is given twice"),
                    ));
                }
            }
            AxisKind::Boolean => {}
        }
        match self.checked_extent() {
            Some(n) if n <= MAX_CELLS => {}
            Some(n) => {
                return Err(invalid(
                    at,
                    format!("axis length {n} (flow bins included) is more than {MAX_CELLS}"),
                ))
            }
            None => {
                return Err(invalid(
                    at,
                    format!("axis length (flow bins included) overflows (at most {MAX_CELLS})"),
                ))
            }
        }
        check_metadata(&self.metadata, &join(at, "metadata"))?;
        check_writer_info(&self.writer_info, &join(at, "writer_info"))
    }
}
