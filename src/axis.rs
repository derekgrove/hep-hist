//! The five UHI axis types and their flow bins.

use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;

use crate::error::{invalid, Result};
use crate::histogram::MAX_CELLS;
use crate::metadata::{
    check_keys, f64_eq_bits, metadata_eq_bits, set_info, slice_f64_eq_bits, text,
    writer_info_eq_bits, Metadata, MetadataValue, WriterInfo,
};

/// A single histogram axis: its kind (bins and flags) plus its `metadata` and `writer_info`.
#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    pub kind: AxisKind,
    pub metadata: Metadata,
    pub writer_info: WriterInfo,
}

/// The five axis kinds defined by `uhi_schema` 1.
///
/// Along each axis, storage arrays lay out bins in order: underflow (if enabled), regular bins, then overflow (if
/// enabled). A category axis's `flow` bin occupies the overflow slot; a boolean axis has two bins (`false`, `true`)
/// and no flow bins.
#[derive(Debug, Clone, PartialEq)]
pub enum AxisKind {
    /// `"regular"`: `bins` uniform bins spanning `[lower, upper)`.
    Regular {
        bins: usize,
        lower: f64,
        upper: f64,
        underflow: bool,
        overflow: bool,
        circular: bool,
    },
    /// `"variable"`: bins bounded by consecutive `edges`.
    Variable {
        edges: Vec<f64>,
        underflow: bool,
        overflow: bool,
        circular: bool,
    },
    /// `"category_str"`: one bin per string in order.
    CategoryStr { categories: Vec<String>, flow: bool },
    /// `"category_int"`: one bin per integer in the given order (not sorted).
    CategoryInt { categories: Vec<i64>, flow: bool },
    /// `"boolean"`: two bins (`false`, then `true`).
    Boolean,
}

/// Classification of where a value lands along an axis.
enum Place {
    Underflow,
    Bin(usize),
    /// Overflow bin, or the flow bin of a category axis.
    Overflow,
}

/// Linearly interpolates between `lower` and `upper` at fraction `z`, matching `boost-histogram`.
fn between(lower: f64, upper: f64, z: f64) -> f64 {
    (1.0 - z) * lower + z * upper
}

/// Returns `(value - lower) / (upper - lower)`, halving operands if `upper - lower` overflows `f64`.
#[inline]
fn fraction(value: f64, lower: f64, upper: f64) -> f64 {
    let span = upper - lower;
    if span.is_finite() {
        (value - lower) / span
    } else {
        (value * 0.5 - lower * 0.5) / (upper * 0.5 - lower * 0.5)
    }
}

/// Locates `value` on a uniform axis from `lower` to `upper`, returning `None` if either bound is non-finite.
///
/// A reversed axis (`lower > upper`) places underflow above `lower`.
#[inline]
fn place_regular(value: f64, bins: usize, lower: f64, upper: f64, circular: bool) -> Option<Place> {
    if !lower.is_finite() || !upper.is_finite() {
        return None;
    }
    // Floating-point rounding can push a value just below the upper bound to `bins`.
    let bin = |z: f64| Place::Bin(((z * bins as f64) as usize).min(bins - 1));
    // Fast path for standard increasing, non-circular regular axes.
    if lower < upper && !circular && bins > 0 {
        return Some(if value >= lower && value < upper {
            bin(fraction(value, lower, upper))
        } else if value < lower {
            Place::Underflow
        } else {
            Place::Overflow
        });
    }
    if value.is_nan() {
        return Some(Place::Overflow);
    }
    if circular && bins > 0 && lower != upper {
        let z = fraction(value, lower, upper).rem_euclid(1.0);
        return Some(if z.is_finite() {
            bin(z)
        } else {
            Place::Overflow
        });
    }
    Some(if lower > upper && bins > 0 {
        if value > lower {
            Place::Underflow
        } else if value <= upper {
            Place::Overflow
        } else {
            bin(fraction(value, lower, upper))
        }
    } else if value < lower {
        Place::Underflow
    } else {
        Place::Overflow
    })
}

/// Locates `value` between `edges`, returning `None` if `edges` has fewer than two elements or non-increasing/non-finite endpoints.
#[inline]
fn place_variable(mut value: f64, edges: &[f64], circular: bool) -> Option<Place> {
    let &[lower, .., upper] = edges else {
        return None;
    };
    if !lower.is_finite() || !upper.is_finite() || lower >= upper {
        return None;
    }
    if circular && !(lower..upper).contains(&value) {
        value = (value - lower).rem_euclid(upper - lower) + lower;
        if value.is_finite() && !(lower..upper).contains(&value) {
            value = lower;
        }
    }
    Some(if value < lower {
        Place::Underflow
    } else if value < upper {
        let after = edges.partition_point(|&edge| edge <= value);
        Place::Bin(after.saturating_sub(1).min(edges.len() - 2))
    } else {
        Place::Overflow
    })
}

/// Maps a [`Place`] to a 0-based bin or storage index given axis flow flags and bin count.
#[inline]
fn index_of_flags(
    place: Place,
    flow: bool,
    underflow: bool,
    overflow: bool,
    bins: usize,
) -> Option<usize> {
    let first = usize::from(flow && underflow);
    match place {
        Place::Underflow => (first == 1).then_some(0),
        Place::Bin(i) => Some(first + i),
        Place::Overflow => (flow && overflow).then_some(first + bins),
    }
}

impl Axis {
    /// Creates an axis of the given `kind` with empty `metadata` and `writer_info`.
    pub fn new(kind: AxisKind) -> Self {
        Axis {
            kind,
            metadata: Metadata::new(),
            writer_info: WriterInfo::new(),
        }
    }

    /// Creates a regular axis with `bins` equal bins from `lower` to `upper`, underflow and overflow enabled, and
    /// `circular = false` (matching `boost-histogram` defaults).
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

    /// Creates a `boost-histogram` `Integer` axis (`hist.axis.Integer`): one bin per integer in `[lower, upper)`, with
    /// underflow and overflow enabled and `circular = false`.
    ///
    /// In UHI this is represented as a regular axis of `upper - lower` bins tagged with
    /// `writer_info["boost-histogram"]["orig_type"] = "Integer"`, whose bounds serialize as JSON integers (see
    /// [`Axis::integer_bounds`]). `upper == lower` produces a valid zero-bin `Integer` axis (as `boost-histogram`
    /// allows for growing axes); `upper < lower` produces an invalid zero-bin axis rejected by [`Axis::validate`] and
    /// [`Histogram::new`](crate::Histogram::new).
    pub fn integer(lower: i32, upper: i32) -> Self {
        let bins = (i64::from(upper) - i64::from(lower)).max(0) as usize;
        Axis::regular(bins, f64::from(lower), f64::from(upper)).with_writer_info(
            "boost-histogram",
            "orig_type",
            "Integer",
        )
    }

    /// Returns `(lower, upper)` as integers if this regular axis represents a `boost-histogram` `Integer` axis.
    ///
    /// Returns `Some` when `writer_info["boost-histogram"]["orig_type"] == "Integer"`, `lower` and `upper` are exact
    /// integers with `|x| <= 2^53`, and `upper - lower == bins`. The JSON and zip writers emit these bounds as JSON
    /// integers (`0`, not `0.0`) because `boost-histogram` rejects float bounds for `axis.Integer`; all other regular
    /// axis bounds are emitted as floats.
    pub fn integer_bounds(&self) -> Option<(i64, i64)> {
        let AxisKind::Regular {
            bins, lower, upper, ..
        } = self.kind
        else {
            return None;
        };
        let boost = self.writer_info.get("boost-histogram");
        let marked = boost.and_then(|m| text(m, "orig_type")) == Some("Integer");
        const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
        let whole = |x: f64| x.fract() == 0.0 && x.abs() <= EXACT;
        let (l, u) = (lower as i64, upper as i64);
        (marked
            && whole(lower)
            && whole(upper)
            && u.checked_sub(l).and_then(|d| usize::try_from(d).ok()) == Some(bins))
        .then_some((l, u))
    }

    /// Creates a variable-width axis from `edges` with underflow and overflow enabled and `circular = false`.
    pub fn variable(edges: impl Into<Vec<f64>>) -> Self {
        Axis::new(AxisKind::Variable {
            edges: edges.into(),
            underflow: true,
            overflow: true,
            circular: false,
        })
    }

    /// Creates a string category axis with its flow bin enabled.
    pub fn category_str<S: Into<String>>(categories: impl IntoIterator<Item = S>) -> Self {
        Axis::new(AxisKind::CategoryStr {
            categories: categories.into_iter().map(Into::into).collect(),
            flow: true,
        })
    }

    /// Creates an integer category axis with its flow bin enabled.
    pub fn category_int(categories: impl Into<Vec<i64>>) -> Self {
        Axis::new(AxisKind::CategoryInt {
            categories: categories.into(),
            flow: true,
        })
    }

    /// Creates a boolean axis (`false` at bin 0, `true` at bin 1).
    pub fn boolean() -> Self {
        Axis::new(AxisKind::Boolean)
    }

    /// Sets `metadata[key] = value` (`hist` reads `name` and `label`).
    pub fn with_metadata(mut self, key: &str, value: impl Into<MetadataValue>) -> Self {
        self.metadata.insert(key.to_string(), value.into());
        self
    }

    /// Sets `writer_info[library][key] = value`.
    pub fn with_writer_info(
        mut self,
        library: &str,
        key: &str,
        value: impl Into<MetadataValue>,
    ) -> Self {
        set_info(&mut self.writer_info, library, key, value);
        self
    }

    /// Sets `underflow` on a regular or variable axis; no-op on other axis kinds.
    pub fn with_underflow(mut self, underflow: bool) -> Self {
        if let AxisKind::Regular { underflow: u, .. } | AxisKind::Variable { underflow: u, .. } =
            &mut self.kind
        {
            *u = underflow;
        }
        self
    }

    /// Sets `overflow` on a regular or variable axis, or `flow` on a category axis; no-op on boolean.
    pub fn with_overflow(mut self, overflow: bool) -> Self {
        match &mut self.kind {
            AxisKind::Regular { overflow: o, .. }
            | AxisKind::Variable { overflow: o, .. }
            | AxisKind::CategoryStr { flow: o, .. }
            | AxisKind::CategoryInt { flow: o, .. } => *o = overflow,
            AxisKind::Boolean => {}
        }
        self
    }

    /// Sets both `underflow` and `overflow` on a regular or variable axis, or `flow` on a category axis; no-op on
    /// boolean.
    pub fn with_flow(self, flow: bool) -> Self {
        self.with_underflow(flow).with_overflow(flow)
    }

    /// Disables all flow bins on this axis (shorthand for `self.with_flow(false)`).
    pub fn without_flow(self) -> Self {
        self.with_flow(false)
    }

    /// Sets `circular` on a regular or variable axis; no-op on other axis kinds.
    pub fn with_circular(mut self, circular: bool) -> Self {
        if let AxisKind::Regular { circular: c, .. } | AxisKind::Variable { circular: c, .. } =
            &mut self.kind
        {
            *c = circular;
        }
        self
    }

    /// The `metadata["name"]` string, if present.
    pub fn name(&self) -> Option<&str> {
        text(&self.metadata, "name")
    }

    /// The `metadata["label"]` string, if present.
    pub fn label(&self) -> Option<&str> {
        text(&self.metadata, "label")
    }

    /// Returns the number of non-flow bins (`bins` for regular, `edges.len() - 1` for variable, category count, or 2
    /// for boolean).
    pub fn bins(&self) -> usize {
        match &self.kind {
            AxisKind::Regular { bins, .. } => *bins,
            AxisKind::Variable { edges, .. } => edges.len().saturating_sub(1),
            AxisKind::CategoryStr { categories, .. } => categories.len(),
            AxisKind::CategoryInt { categories, .. } => categories.len(),
            AxisKind::Boolean => 2,
        }
    }

    /// Returns whether this axis has an underflow bin (only regular and variable axes can).
    pub fn underflow(&self) -> bool {
        match self.kind {
            AxisKind::Regular { underflow, .. } | AxisKind::Variable { underflow, .. } => underflow,
            _ => false,
        }
    }

    /// Returns whether this axis has a trailing flow bin (overflow for regular/variable, or `flow` for category axes).
    pub fn overflow(&self) -> bool {
        match self.kind {
            AxisKind::Regular { overflow, .. } | AxisKind::Variable { overflow, .. } => overflow,
            AxisKind::CategoryStr { flow, .. } | AxisKind::CategoryInt { flow, .. } => flow,
            AxisKind::Boolean => false,
        }
    }

    /// Returns whether this axis wraps values circularly (only regular and variable axes can).
    pub fn circular(&self) -> bool {
        matches!(
            self.kind,
            AxisKind::Regular { circular: true, .. } | AxisKind::Variable { circular: true, .. }
        )
    }

    /// Returns the storage extent along this axis (bins plus enabled flow bins, saturating at `usize::MAX`).
    pub fn extent(&self) -> usize {
        self.checked_extent().unwrap_or(usize::MAX)
    }

    /// Checked `bins + underflow + overflow`, returning `None` on `usize` overflow.
    fn checked_extent(&self) -> Option<usize> {
        self.bins()
            .checked_add(self.underflow() as usize + self.overflow() as usize)
    }

    /// Returns the `bins + 1` bin edges for regular and variable axes (`None` for other kinds).
    ///
    /// Regular edges are computed as `(1 - z) * lower + z * upper` with `z = i / bins` (matching `boost-histogram`;
    /// `[lower]` when `bins == 0`), and `Integer` axis edges (see [`Axis::integer_bounds`]) as `lower + i`.
    pub fn edges(&self) -> Option<Vec<f64>> {
        if let Some((lower, upper)) = self.integer_bounds() {
            return Some((lower..=upper).map(|edge| edge as f64).collect());
        }
        match &self.kind {
            AxisKind::Regular { bins: 0, lower, .. } => Some(vec![*lower]),
            AxisKind::Regular {
                bins, lower, upper, ..
            } => {
                let edge = |i| between(*lower, *upper, i as f64 / *bins as f64);
                Some((0..=*bins).map(edge).collect())
            }
            AxisKind::Variable { edges, .. } => Some(edges.clone()),
            _ => None,
        }
    }

    /// The bin midpoints of a regular or variable axis (`None` for the others).
    pub fn centers(&self) -> Option<Vec<f64>> {
        match &self.kind {
            AxisKind::Regular {
                bins, lower, upper, ..
            } => {
                let center = |i| between(*lower, *upper, (i as f64 + 0.5) / *bins as f64);
                Some((0..*bins).map(center).collect())
            }
            AxisKind::Variable { edges, .. } => {
                Some(edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect())
            }
            _ => None,
        }
    }

    /// The bin widths (`edge[i + 1] - edge[i]`) of a regular or variable axis (`None` for the others); negative for
    /// a reversed regular axis, matching boost-histogram.
    pub fn widths(&self) -> Option<Vec<f64>> {
        let edges = self.edges()?;
        Some(edges.windows(2).map(|w| w[1] - w[0]).collect())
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

    /// Maps `place` to a 0-based bin index (or storage index when `flow` is `true`), returning `None` for excluded or
    /// disabled flow bins.
    #[inline]
    fn index_of(&self, place: Place, flow: bool) -> Option<usize> {
        index_of_flags(place, flow, self.underflow(), self.overflow(), self.bins())
    }

    /// Returns the bin index of a floating-point `value` on a regular or variable axis (`None` on other axis kinds, or
    /// when `value` falls in an excluded or absent flow bin).
    ///
    /// When `flow` is `true`, `0` is the underflow bin (if enabled) and indices can be passed directly to
    /// [`Histogram::position`](crate::Histogram::position).
    #[inline]
    pub fn index_f64(&self, value: f64, flow: bool) -> Option<usize> {
        let (place, underflow, overflow, bins) = match &self.kind {
            AxisKind::Regular {
                bins,
                lower,
                upper,
                underflow,
                overflow,
                circular,
            } => (
                place_regular(value, *bins, *lower, *upper, *circular)?,
                *underflow,
                *overflow,
                *bins,
            ),
            AxisKind::Variable {
                edges,
                underflow,
                overflow,
                circular,
            } => (
                place_variable(value, edges, *circular)?,
                *underflow,
                *overflow,
                edges.len() - 1,
            ),
            _ => return None,
        };
        index_of_flags(place, flow, underflow, overflow, bins)
    }

    /// Returns the bin index of a string `value` on a `category_str` axis (`None` on other axis kinds, or when
    /// `value` is absent and the flow bin is excluded or disabled).
    pub fn index_str(&self, value: &str, flow: bool) -> Option<usize> {
        let bin = self.categories_str()?.iter().position(|c| c == value);
        self.index_of(bin.map_or(Place::Overflow, Place::Bin), flow)
    }

    /// Returns the bin index of an integer `value` on a `category_int` axis or a `boost-histogram` `Integer` axis
    /// (see [`Axis::integer_bounds`]); returns `None` on other axis kinds or when `value` falls in an excluded or
    /// absent flow bin.
    pub fn index_int(&self, value: i64, flow: bool) -> Option<usize> {
        let place = if let AxisKind::CategoryInt { categories, .. } = &self.kind {
            let bin = categories.iter().position(|&c| c == value);
            bin.map_or(Place::Overflow, Place::Bin)
        } else {
            let (lower, upper) = self.integer_bounds()?;
            let offset = i128::from(value) - i128::from(lower);
            if self.circular() && lower < upper {
                Place::Bin(offset.rem_euclid(i128::from(upper - lower)) as usize)
            } else if value < lower {
                Place::Underflow
            } else if value >= upper {
                Place::Overflow
            } else {
                Place::Bin(offset as usize)
            }
        };
        self.index_of(place, flow)
    }

    /// Returns the bin index of a boolean `value` on a `boolean` axis (`false` -> `0`, `true` -> `1`), or `None` on
    /// other axis kinds.
    pub fn index_bool(&self, value: bool, _flow: bool) -> Option<usize> {
        matches!(self.kind, AxisKind::Boolean).then_some(usize::from(value))
    }

    /// Bit-exact equality of kind, `metadata`, and `writer_info`: all `NaN` floats compare equal and non-NaN floats
    /// are compared by `to_bits()`.
    pub fn eq_bits(&self, other: &Self) -> bool {
        let same_kind = match (&self.kind, &other.kind) {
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
            _ => self.kind == other.kind,
        };
        same_kind
            && metadata_eq_bits(&self.metadata, &other.metadata)
            && writer_info_eq_bits(&self.writer_info, &other.writer_info)
    }

    /// Returns the schema `type` name for this axis.
    pub fn type_name(&self) -> &'static str {
        match &self.kind {
            AxisKind::Regular { .. } => "regular",
            AxisKind::Variable { .. } => "variable",
            AxisKind::CategoryStr { .. } => "category_str",
            AxisKind::CategoryInt { .. } => "category_int",
            AxisKind::Boolean => "boolean",
        }
    }

    /// Validates this axis against UHI and `boost-histogram` invariants, prefixing error paths with `at`.
    ///
    /// Regular axes must have finite `lower` and `upper`, with `lower != upper` when `bins > 0` (`upper < lower` is
    /// permitted) and `bins == 0` allowed only for a `boost-histogram` `Integer` axis with `lower == upper` (see
    /// [`Axis::integer_bounds`]). Variable axes need at least two finite, strictly increasing edges. Categories must
    /// be unique, every axis extent (flow included) must be at most [`MAX_CELLS`], and metadata keys must be
    /// non-empty.
    pub fn validate(&self, at: &str) -> Result<()> {
        self.check().map_err(|e| e.within(at))
    }

    /// Validates this axis with unprefixed error paths relative to the axis itself.
    pub(crate) fn check(&self) -> Result<()> {
        match &self.kind {
            AxisKind::Regular {
                bins, lower, upper, ..
            } => {
                let problem = if !lower.is_finite() || !upper.is_finite() {
                    "is not finite"
                } else if *bins == 0 && self.integer_bounds().is_none() {
                    "has no bins"
                } else if *bins > 0 && lower == upper {
                    "has zero width"
                } else {
                    ""
                };
                if !problem.is_empty() {
                    let reason = format!("a regular axis from {lower} to {upper} {problem}");
                    return Err(invalid("", reason));
                }
            }
            AxisKind::Variable { edges, .. } => check_edges(edges)?,
            AxisKind::CategoryStr { categories, .. } => check_unique(categories)?,
            AxisKind::CategoryInt { categories, .. } => check_unique(categories)?,
            AxisKind::Boolean => {}
        }
        match self.checked_extent() {
            Some(n) if n <= MAX_CELLS => check_keys(&self.metadata, &self.writer_info),
            Some(n) => Err(invalid(
                "",
                format!("axis length {n} (flow bins included) is more than {MAX_CELLS}"),
            )),
            None => Err(invalid(
                "",
                format!("axis length (flow bins included) overflows (at most {MAX_CELLS})"),
            )),
        }
    }
}

fn check_edges(edges: &[f64]) -> Result<()> {
    let reason = if edges.len() < 2 {
        let n = edges.len();
        format!("a variable axis needs at least two edges, not {n}")
    } else if let Some(k) = edges.iter().position(|e| !e.is_finite()) {
        format!("edge {k} is {}, not finite", edges[k])
    } else if let Some(k) = edges.windows(2).position(|w| w[0] >= w[1]) {
        let (next, a, b) = (k + 1, edges[k], edges[k + 1]);
        format!("the edges must increase, but edge {k} is {a} and edge {next} is {b}")
    } else {
        return Ok(());
    };
    Err(invalid("edges", reason))
}

fn check_unique<T: Eq + Hash + Debug>(categories: &[T]) -> Result<()> {
    let mut seen = HashSet::with_capacity(categories.len());
    match categories.iter().find(|c| !seen.insert(*c)) {
        Some(c) => Err(invalid(
            "categories",
            format!("the category {c:?} is given twice"),
        )),
        None => Ok(()),
    }
}
