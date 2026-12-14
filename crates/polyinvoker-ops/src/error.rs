use polyinvoker_geo::{AttributeDomain, GeoError, Geometry};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum OpError {
    #[error("operator '{op}' expected {expected} input(s), got {actual}")]
    InputCountMismatch {
        op: &'static str,
        expected: &'static str,
        actual: usize,
    },

    #[error("invalid parameter '{param}' for operator '{op}': {reason}")]
    InvalidParam {
        op: &'static str,
        param: &'static str,
        reason: String,
    },

    #[error("{0}")]
    GroupNotFound(String),

    #[error(
        "group '{name}' has conflicting domains across merged inputs ({first:?} vs {second:?})"
    )]
    GroupDomainConflict {
        name: String,
        first: AttributeDomain,
        second: AttributeDomain,
    },

    #[error("geometry kernel error: {0}")]
    Geo(#[from] GeoError),

    #[error("I/O error: {0}")]
    Io(#[from] polyinvoker_io::IoError),

    #[error("expression error: {0}")]
    Expr(String),
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0usize; b_chars.len() + 1];
    for (i, &ca) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_chars.len()]
}

/// Suggests the closest matching candidate using case-insensitive substring and Levenshtein distance.
pub fn suggest_closest<'a, I>(query: &str, candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    let q_low = query.to_ascii_lowercase();
    let mut best: Option<(usize, &str)> = None;
    for cand in candidates {
        let c_low = cand.to_ascii_lowercase();
        let dist = if c_low.contains(&q_low) || q_low.contains(&c_low) {
            c_low.len().abs_diff(q_low.len())
        } else {
            edit_distance(&q_low, &c_low)
        };
        let threshold = (q_low.len().max(c_low.len()) / 2).max(2);
        if dist <= threshold && best.is_none_or(|(bd, _)| dist < bd) {
            best = Some((dist, cand));
        }
    }
    best.map(|(_, s)| s)
}

impl OpError {
    /// Builds a diagnostic [`OpError::GroupNotFound`] listing available groups (with domains/counts) and closest match.
    pub fn group_not_found(geo: &Geometry, requested: &str) -> Self {
        let mut available: Vec<String> = geo
            .groups
            .iter()
            .take(12)
            .map(|(name, grp)| {
                let count = grp.mask.iter().filter(|&&b| b).count();
                format!("'{name}' ({:?}, {count})", grp.domain)
            })
            .collect();
        if geo.groups.len() > 12 {
            available.push(format!("... +{} more", geo.groups.len() - 12));
        }
        let avail_str = if available.is_empty() {
            "<none>".to_string()
        } else {
            available.join(", ")
        };
        let mut msg = format!(
            "group '{requested}' not found on input geometry (available groups: [{avail_str}])"
        );
        if let Some(hint) = suggest_closest(requested, geo.groups.keys().map(String::as_str)) {
            msg.push_str(&format!("; did you mean '{hint}'?"));
        }
        Self::GroupNotFound(msg)
    }

    /// Builds a diagnostic [`OpError::InvalidParam`] when a named attribute is absent, listing existing attributes.
    pub fn attrib_not_found(
        geo: &Geometry,
        op: &'static str,
        param: &'static str,
        domain: Option<AttributeDomain>,
        requested: &str,
    ) -> Self {
        let single;
        let domains: &[AttributeDomain] = match domain {
            Some(d) => {
                single = [d];
                &single
            }
            None => &[
                AttributeDomain::Point,
                AttributeDomain::Primitive,
                AttributeDomain::Vertex,
                AttributeDomain::Detail,
            ],
        };
        let mut names_only: Vec<&str> = Vec::new();
        let mut formatted: Vec<String> = Vec::new();
        for &d in domains {
            for (k, col) in geo.attribs(d) {
                names_only.push(k.as_str());
                formatted.push(if domain.is_some() {
                    format!("'{k}' ({:?})", col.data_type())
                } else {
                    format!("'{k}' ({d:?} {:?})", col.data_type())
                });
            }
        }
        let domain_label = match domain {
            Some(d) => format!("{d:?} domain"),
            None => "geometry".to_string(),
        };
        let avail_str = if formatted.is_empty() {
            "<none>".to_string()
        } else {
            formatted
                .into_iter()
                .take(16)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut reason = format!(
            "attribute '{requested}' not found on {domain_label} (available: [{avail_str}])"
        );
        if let Some(hint) = suggest_closest(requested, names_only) {
            reason.push_str(&format!("; did you mean '{hint}'?"));
        }
        Self::InvalidParam { op, param, reason }
    }
}
