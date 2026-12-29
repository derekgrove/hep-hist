//! The five axis types of the schema, with their flow bins.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;

use crate::error::{invalid, Result};
use crate::histogram::MAX_CELLS;
use crate::metadata::{
    check_keys, metadata_eq_bits, set_info, slice_f64_eq_bits, text, writer_info_eq_bits, Metadata,
    MetadataValue, WriterInfo,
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

/// Where a value falls along an axis.
enum Place {
    Underflow,
    Bin(usize),
    /// The bin after the bins: the overflow, or a category axis's flow bin.
    Overflow,
}

/// The point a fraction `z` of the way from `lower` to `upper`, as boost-histogram computes it.
fn between(lower: f64, upper: f64, z: f64) -> f64 {
    (1.0 - z) * lower + z * upper
}

/// How far `value` is on the way from `lower` to `upper`; by their halves when the distance is beyond `f64`.
fn fraction(value: f64, lower: f64, upper: f64) -> f64 {
    let span = upper - lower;
    if span.is_finite() {
        (value - lower) / span
    } else {
        (value * 0.5 - lower * 0.5) / (upper * 0.5 - lower * 0.5)
    }
}

/// Where `value` falls among equal bins from `lower` to `upper`; `None` if these are not finite. A reversed axis
/// (`lower > upper`) has its underflow above `lower`.
fn place_regular(value: f64, bins: usize, lower: f64, upper: f64, circular: bool) -> Option<Place> {
    if !lower.is_finite() || !upper.is_finite() {
        return None;
    }
    // Rounding can take a value just below the end of the axis past its last bin.
    let bin = |z: f64| Place::Bin(((z * bins as f64) as usize).min(bins - 1));
    let (before, after) = if lower > upper && bins > 0 {
        (value > lower, value <= upper)
    } else {
        (value < lower, value >= upper)
    };
    Some(if value.is_nan() {
        Place::Overflow
    } else if circular && bins > 0 && lower != upper {
        let z = fraction(value, lower, upper).rem_euclid(1.0);
        if z.is_finite() {
            bin(z)
        } else {
            Place::Overflow
        }
    } else if before {
        Place::Underflow
    } else if after || bins == 0 {
        Place::Overflow
    } else {
        bin(fraction(value, lower, upper))
    })
}

/// Where `value` falls between `edges`; `None` if they do not go up from one finite number to another.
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
        Axis::regular(bins, f64::from(lower), f64::from(upper)).with_writer_info(
            "boost-histogram",
            "orig_type",
            "Integer",
        )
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
        match self.kind {
            AxisKind::Regular { underflow, .. } | AxisKind::Variable { underflow, .. } => underflow,
            _ => false,
        }
    }

    /// Whether the storage holds a bin after the bins: the overflow bin, or a category axis's flow bin.
    pub fn overflow(&self) -> bool {
        match self.kind {
            AxisKind::Regular { overflow, .. } | AxisKind::Variable { overflow, .. } => overflow,
            AxisKind::CategoryStr { flow, .. } | AxisKind::CategoryInt { flow, .. } => flow,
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
        self.checked_extent().unwrap_or(usize::MAX)
    }

    /// Checked `bins + underflow + overflow`, or `None` if it overflows `usize`.
    fn checked_extent(&self) -> Option<usize> {
        self.bins()
            .checked_add(self.underflow() as usize + self.overflow() as usize)
    }

    /// The `bins + 1` edges of a regular or variable axis (`None` for the others). A regular axis's edge `i` is
    /// `(1 - z) * lower + z * upper` with `z = i / bins`, as boost-histogram computes it (`[lower]` without bins);
    /// an Integer axis's (see [`Axis::integer_bounds`]) is `lower + i`, as boost-histogram's Integer axis gives it.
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

    /// The index of `place` among the bins, or among all the storage holds with `flow`; `None` for a flow bin that
    /// is excluded or absent.
    fn index_of(&self, place: Place, flow: bool) -> Option<usize> {
        let first = (flow && self.underflow()) as usize;
        match place {
            Place::Underflow => (first == 1).then_some(0),
            Place::Bin(i) => Some(first + i),
            Place::Overflow => (flow && self.overflow()).then(|| first + self.bins()),
        }
    }

    /// The bin index of a floating-point `value` on a regular or variable axis (`None` on other axis kinds, or when
    /// `value` falls in a flow bin that is excluded or absent). With `flow`, `0` is the underflow bin when present
    /// and indices can be passed directly to [`Histogram::position`](crate::Histogram::position).
    pub fn index_f64(&self, value: f64, flow: bool) -> Option<usize> {
        let place = match &self.kind {
            AxisKind::Regular {
                bins,
                lower,
                upper,
                circular,
                ..
            } => place_regular(value, *bins, *lower, *upper, *circular),
            AxisKind::Variable {
                edges, circular, ..
            } => place_variable(value, edges, *circular),
            _ => None,
        };
        self.index_of(place?, flow)
    }

    /// The bin index of a string `value` on a `category_str` axis (`None` on other axis kinds, or when `value` is
    /// absent and the flow bin is excluded or disabled).
    pub fn index_str(&self, value: &str, flow: bool) -> Option<usize> {
        let bin = self.categories_str()?.iter().position(|c| c == value);
        self.index_of(bin.map_or(Place::Overflow, Place::Bin), flow)
    }

    /// The bin index of an integer `value` on a `category_int` axis or a boost-histogram `Integer` axis (see
    /// [`Axis::integer_bounds`]); `None` on other axis kinds, or when `value` falls in a flow bin that is excluded
    /// or absent.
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

    /// The bin index of a boolean `value` on a `boolean` axis (`false` -> `0`, `true` -> `1`); `None` on other axis
    /// kinds.
    pub fn index_bool(&self, value: bool, _flow: bool) -> Option<usize> {
        matches!(self.kind, AxisKind::Boolean).then_some(usize::from(value))
    }

    /// The numbers that place a regular (its bounds) or variable (its edges) axis; none for the others.
    fn coordinates(&self) -> Cow<'_, [f64]> {
        match &self.kind {
            AxisKind::Regular { lower, upper, .. } => vec![*lower, *upper].into(),
            AxisKind::Variable { edges, .. } => edges.into(),
            _ => Cow::default(),
        }
    }

    /// Bit-exact equality of kind, `metadata`, and `writer_info`: all `NaN` floats compare equal and non-NaN floats
    /// are compared by `to_bits()`.
    pub fn eq_bits(&self, other: &Self) -> bool {
        let shape = |a: &Axis| (a.type_name(), a.bins(), a.underflow(), a.overflow());
        shape(self) == shape(other)
            && self.circular() == other.circular()
            && slice_f64_eq_bits(&self.coordinates(), &other.coordinates())
            && self.categories_str() == other.categories_str()
            && self.categories_int() == other.categories_int()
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
        self.check().map_err(|e| e.within(at))
    }

    /// As [`validate`](Axis::validate), with errors placed within the axis.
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
