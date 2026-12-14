use glam::{Quat, Vec2, Vec3, Vec4};
use polyinvoker_geo::{AttributeColumn, AttributeDomain, AttributeType, AttributeValue, Geometry};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

/// Ergonomic untagged literal for `attrib_create` in TOML/JSON (`"concrete"`, `1`, `0.5`, `[r,g,b,a]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum LiteralAttrValue {
    Bool(bool),
    I32(i32),
    F32(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    String(String),
}

impl LiteralAttrValue {
    pub fn into_attribute_value(
        self,
        attr_name: &str,
        explicit_type: Option<AttributeType>,
    ) -> Result<AttributeValue, OpError> {
        match &self {
            Self::F32(f) if !f.is_finite() => {
                return Err(OpError::InvalidParam {
                    op: "attrib_create",
                    param: "value",
                    reason: "float attribute value must be finite".to_string(),
                });
            }
            Self::Vec2(v) if v.iter().any(|x| !x.is_finite()) => {
                return Err(OpError::InvalidParam {
                    op: "attrib_create",
                    param: "value",
                    reason: "Vec2 attribute value must be finite".to_string(),
                });
            }
            Self::Vec3(v) if v.iter().any(|x| !x.is_finite()) => {
                return Err(OpError::InvalidParam {
                    op: "attrib_create",
                    param: "value",
                    reason: "Vec3 attribute value must be finite".to_string(),
                });
            }
            Self::Vec4(v) if v.iter().any(|x| !x.is_finite()) => {
                return Err(OpError::InvalidParam {
                    op: "attrib_create",
                    param: "value",
                    reason: "Vec4/Quat attribute value must be finite".to_string(),
                });
            }
            _ => {}
        }
        match (self, explicit_type) {
            (Self::Bool(b), None | Some(AttributeType::Bool)) => Ok(AttributeValue::Bool(b)),
            (Self::I32(i), None | Some(AttributeType::I32)) => Ok(AttributeValue::I32(i)),
            (Self::I32(i), Some(AttributeType::F32)) => Ok(AttributeValue::F32(i as f32)),
            (Self::I32(i), Some(AttributeType::Bool)) => Ok(AttributeValue::Bool(i != 0)),
            (Self::F32(f), None | Some(AttributeType::F32)) => Ok(AttributeValue::F32(f)),
            (Self::F32(f), Some(AttributeType::I32)) => Ok(AttributeValue::I32(f as i32)),
            (Self::Vec2(v), None | Some(AttributeType::Vec2)) => Ok(AttributeValue::Vec2(v)),
            (Self::Vec3(v), None | Some(AttributeType::Vec3)) => Ok(AttributeValue::Vec3(v)),
            (Self::Vec3(v), Some(AttributeType::Vec4)) => {
                Ok(AttributeValue::Vec4([v[0], v[1], v[2], 0.0]))
            }
            (Self::Vec4(v), Some(AttributeType::Quat)) => Ok(AttributeValue::Quat(
                polyinvoker_geo::normalize_quat_safe(Quat::from_array(v)).to_array(),
            )),
            (Self::Vec4(v), None) if attr_name == "orient" => Ok(AttributeValue::Quat(
                polyinvoker_geo::normalize_quat_safe(Quat::from_array(v)).to_array(),
            )),
            (Self::Vec4(v), None | Some(AttributeType::Vec4)) => Ok(AttributeValue::Vec4(v)),
            (Self::String(s), None | Some(AttributeType::String)) => Ok(AttributeValue::String(s)),
            (val, Some(dt)) => Err(OpError::InvalidParam {
                op: "attrib_create",
                param: "value",
                reason: format!("cannot coerce value {val:?} to explicit attr_type {dt:?}"),
            }),
        }
    }
}

fn default_point_domain() -> AttributeDomain {
    AttributeDomain::Point
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttribCreateParams {
    pub name: String,
    #[serde(default = "default_point_domain")]
    pub domain: AttributeDomain,
    pub value: LiteralAttrValue,
    #[serde(default)]
    pub attr_type: Option<AttributeType>,
    #[serde(default)]
    pub group: Option<String>,
}

fn resolve_domain_mask(
    geo: &Geometry,
    target_domain: AttributeDomain,
    group_name: &str,
) -> Result<Vec<bool>, OpError> {
    let grp = geo
        .get_group(group_name)
        .ok_or_else(|| OpError::group_not_found(geo, group_name))?;
    if grp.domain == target_domain {
        return Ok(grp.mask.as_ref().clone());
    }
    let pt_mask = geo
        .resolve_point_mask(group_name)
        .ok_or_else(|| OpError::group_not_found(geo, group_name))?;
    match target_domain {
        AttributeDomain::Point => Ok(pt_mask),
        AttributeDomain::Vertex => Ok(geo
            .topology
            .vertex_to_point
            .iter()
            .map(|&pt| pt_mask[pt as usize])
            .collect()),
        AttributeDomain::Primitive => Ok((0..geo.prim_count())
            .map(|p| {
                let pts = geo.topology.prim_points(p);
                !pts.is_empty() && pts.iter().all(|&pt| pt_mask[pt as usize])
            })
            .collect()),
        AttributeDomain::Detail => Ok(vec![pt_mask.iter().any(|&b| b)]),
    }
}

pub fn eval_attrib_create(
    input: &Geometry,
    params: &AttribCreateParams,
) -> Result<Geometry, OpError> {
    let name = params.name.trim();
    if name.is_empty() {
        return Err(OpError::InvalidParam {
            op: "attrib_create",
            param: "name",
            reason: "attribute name must not be empty".to_string(),
        });
    }
    if params.domain == AttributeDomain::Point
        && name == "P"
        && params.attr_type != Some(AttributeType::Vec3)
        && !matches!(params.value, LiteralAttrValue::Vec3(_))
    {
        return Err(OpError::InvalidParam {
            op: "attrib_create",
            param: "name",
            reason: "point attribute 'P' must always have Vec3 type".to_string(),
        });
    }

    let val = params
        .value
        .clone()
        .into_attribute_value(name, params.attr_type)?;
    let len = input.domain_len(params.domain);
    let mut out = input.clone();

    match &params.group {
        None => {
            let col = AttributeColumn::filled_value(&val, len);
            out.insert_attrib(params.domain, name.to_string(), col)?;
        }
        Some(gname) => {
            let mask = resolve_domain_mask(input, params.domain, gname)?;
            let mut col = match out.get_attrib(params.domain, name) {
                Some(existing) => {
                    if existing.data_type() != val.data_type() {
                        return Err(OpError::Geo(
                            polyinvoker_geo::GeoError::AttributeTypeMismatch {
                                name: name.to_string(),
                                expected: existing.data_type(),
                                actual: val.data_type(),
                            },
                        ));
                    }
                    existing.clone()
                }
                None => AttributeColumn::filled_default(val.data_type(), name, len),
            };
            apply_masked_value(&mut col, &mask, &val);
            out.insert_attrib(params.domain, name.to_string(), col)?;
        }
    }

    Ok(out)
}

fn apply_masked_value(col: &mut AttributeColumn, mask: &[bool], val: &AttributeValue) {
    match (col, val) {
        (AttributeColumn::F32(c), AttributeValue::F32(v)) => {
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = *v;
                }
            }
        }
        (AttributeColumn::I32(c), AttributeValue::I32(v)) => {
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = *v;
                }
            }
        }
        (AttributeColumn::Bool(c), AttributeValue::Bool(v)) => {
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = *v;
                }
            }
        }
        (AttributeColumn::Vec2(c), AttributeValue::Vec2(v)) => {
            let val = Vec2::from_array(*v);
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = val;
                }
            }
        }
        (AttributeColumn::Vec3(c), AttributeValue::Vec3(v)) => {
            let val = Vec3::from_array(*v);
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = val;
                }
            }
        }
        (AttributeColumn::Vec4(c), AttributeValue::Vec4(v)) => {
            let val = Vec4::from_array(*v);
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = val;
                }
            }
        }
        (AttributeColumn::Quat(c), AttributeValue::Quat(v)) => {
            let val = Quat::from_array(*v);
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = val;
                }
            }
        }
        (AttributeColumn::String(c), AttributeValue::String(v)) => {
            let slice = std::sync::Arc::make_mut(c);
            for (i, &m) in mask.iter().enumerate() {
                if m {
                    slice[i] = v.clone();
                }
            }
        }
        _ => {}
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PromoteMethod {
    #[default]
    #[serde(alias = "mean")]
    Average,
    Min,
    Max,
    Sum,
    First,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttribPromoteParams {
    pub name: String,
    pub from_domain: AttributeDomain,
    pub to_domain: AttributeDomain,
    #[serde(default)]
    pub new_name: Option<String>,
    #[serde(default)]
    pub method: PromoteMethod,
    #[serde(default = "default_true")]
    pub delete_original: bool,
}

pub fn eval_attrib_promote(
    input: &Geometry,
    params: &AttribPromoteParams,
) -> Result<Geometry, OpError> {
    let src_col = input
        .get_attrib(params.from_domain, &params.name)
        .ok_or_else(|| {
            OpError::attrib_not_found(
                input,
                "attrib_promote",
                "name",
                Some(params.from_domain),
                &params.name,
            )
        })?;

    let dst_name = params
        .new_name
        .as_deref()
        .unwrap_or(&params.name)
        .to_string();

    if params.from_domain == params.to_domain {
        let mut out = input.clone();
        if dst_name != params.name {
            out.insert_attrib(params.to_domain, dst_name, src_col.clone())?;
            if params.delete_original
                && !(params.from_domain == AttributeDomain::Point && params.name == "P")
            {
                out.attribs_mut(params.from_domain).remove(&params.name);
            }
        }
        return Ok(out);
    }

    let target_len = input.domain_len(params.to_domain);
    // Build CSR-style source indices list per destination element.
    let contributors =
        build_domain_mapping(input, params.from_domain, params.to_domain, target_len);

    let promoted = aggregate_column(src_col, &dst_name, &contributors, params.method);

    let mut out = input.clone();
    if params.delete_original
        && (dst_name != params.name || params.from_domain != params.to_domain)
        && !(params.from_domain == AttributeDomain::Point && params.name == "P")
    {
        out.attribs_mut(params.from_domain).remove(&params.name);
    }
    out.insert_attrib(params.to_domain, dst_name, promoted)?;
    Ok(out)
}

fn build_domain_mapping(
    geo: &Geometry,
    from: AttributeDomain,
    to: AttributeDomain,
    target_len: usize,
) -> Vec<Vec<usize>> {
    let mut buckets = vec![Vec::new(); target_len];
    match (from, to) {
        (AttributeDomain::Detail, _) => {
            for b in &mut buckets {
                b.push(0);
            }
        }
        (_, AttributeDomain::Detail) => {
            let src_len = geo.domain_len(from);
            buckets[0] = (0..src_len).collect();
        }
        (AttributeDomain::Point, AttributeDomain::Vertex) => {
            for (v_idx, &pt) in geo.topology.vertex_to_point.iter().enumerate() {
                buckets[v_idx].push(pt as usize);
            }
        }
        (AttributeDomain::Vertex, AttributeDomain::Point) => {
            for (v_idx, &pt) in geo.topology.vertex_to_point.iter().enumerate() {
                buckets[pt as usize].push(v_idx);
            }
        }
        (AttributeDomain::Primitive, AttributeDomain::Vertex) => {
            for p_idx in 0..geo.prim_count() {
                for v_idx in geo.topology.prim_vertex_range(p_idx) {
                    buckets[v_idx].push(p_idx);
                }
            }
        }
        (AttributeDomain::Vertex, AttributeDomain::Primitive) => {
            for (p_idx, bucket) in buckets.iter_mut().enumerate().take(geo.prim_count()) {
                bucket.extend(geo.topology.prim_vertex_range(p_idx));
            }
        }
        (AttributeDomain::Point, AttributeDomain::Primitive) => {
            for (p_idx, bucket) in buckets.iter_mut().enumerate().take(geo.prim_count()) {
                for &pt in geo.topology.prim_points(p_idx) {
                    bucket.push(pt as usize);
                }
            }
        }
        (AttributeDomain::Primitive, AttributeDomain::Point) => {
            for p_idx in 0..geo.prim_count() {
                for &pt in geo.topology.prim_points(p_idx) {
                    buckets[pt as usize].push(p_idx);
                }
            }
        }
        _ => {}
    }
    buckets
}

fn aggregate_f32(vals: &[f32], indices: &[usize], method: PromoteMethod, def: f32) -> f32 {
    if indices.is_empty() {
        return def;
    }
    match method {
        PromoteMethod::First => vals[indices[0]],
        PromoteMethod::Sum => indices.iter().map(|&i| vals[i]).sum(),
        PromoteMethod::Average => {
            indices.iter().map(|&i| vals[i]).sum::<f32>() / indices.len() as f32
        }
        PromoteMethod::Min => indices
            .iter()
            .map(|&i| vals[i])
            .fold(f32::INFINITY, f32::min),
        PromoteMethod::Max => indices
            .iter()
            .map(|&i| vals[i])
            .fold(f32::NEG_INFINITY, f32::max),
    }
}

fn aggregate_column(
    src: &AttributeColumn,
    attr_name: &str,
    contributors: &[Vec<usize>],
    method: PromoteMethod,
) -> AttributeColumn {
    let def = AttributeValue::semantic_default(src.data_type(), attr_name);
    match (src, def) {
        (AttributeColumn::F32(v), AttributeValue::F32(d)) => AttributeColumn::from_f32(
            contributors
                .iter()
                .map(|idxs| aggregate_f32(v, idxs, method, d))
                .collect(),
        ),
        (AttributeColumn::I32(v), AttributeValue::I32(d)) => AttributeColumn::from_i32(
            contributors
                .iter()
                .map(|idxs| {
                    if idxs.is_empty() {
                        return d;
                    }
                    match method {
                        PromoteMethod::First => v[idxs[0]],
                        PromoteMethod::Sum => idxs
                            .iter()
                            .fold(0i64, |acc, &i| acc.saturating_add(v[i] as i64))
                            .clamp(i32::MIN as i64, i32::MAX as i64)
                            as i32,
                        PromoteMethod::Average => {
                            let s: i64 = idxs.iter().map(|&i| v[i] as i64).sum();
                            (s / idxs.len() as i64) as i32
                        }
                        PromoteMethod::Min => idxs.iter().map(|&i| v[i]).min().unwrap_or(d),
                        PromoteMethod::Max => idxs.iter().map(|&i| v[i]).max().unwrap_or(d),
                    }
                })
                .collect(),
        ),
        (AttributeColumn::Bool(v), AttributeValue::Bool(d)) => AttributeColumn::from_bool(
            contributors
                .iter()
                .map(|idxs| {
                    if idxs.is_empty() {
                        return d;
                    }
                    match method {
                        PromoteMethod::First => v[idxs[0]],
                        PromoteMethod::Min => idxs.iter().all(|&i| v[i]),
                        PromoteMethod::Max | PromoteMethod::Sum => idxs.iter().any(|&i| v[i]),
                        PromoteMethod::Average => {
                            let trues = idxs.iter().filter(|&&i| v[i]).count();
                            trues * 2 >= idxs.len()
                        }
                    }
                })
                .collect(),
        ),
        (AttributeColumn::Vec2(v), AttributeValue::Vec2(d)) => {
            let dv = Vec2::from_array(d);
            AttributeColumn::from_vec2(
                contributors
                    .iter()
                    .map(|idxs| {
                        if idxs.is_empty() {
                            return dv;
                        }
                        match method {
                            PromoteMethod::First => v[idxs[0]],
                            PromoteMethod::Sum => idxs.iter().map(|&i| v[i]).sum(),
                            PromoteMethod::Average => {
                                idxs.iter().map(|&i| v[i]).sum::<Vec2>() / idxs.len() as f32
                            }
                            PromoteMethod::Min => idxs
                                .iter()
                                .map(|&i| v[i])
                                .fold(Vec2::splat(f32::INFINITY), Vec2::min),
                            PromoteMethod::Max => idxs
                                .iter()
                                .map(|&i| v[i])
                                .fold(Vec2::splat(f32::NEG_INFINITY), Vec2::max),
                        }
                    })
                    .collect(),
            )
        }
        (AttributeColumn::Vec3(v), AttributeValue::Vec3(d)) => {
            let dv = Vec3::from_array(d);
            let is_normal = attr_name == "N";
            AttributeColumn::from_vec3(
                contributors
                    .iter()
                    .map(|idxs| {
                        if idxs.is_empty() {
                            return dv;
                        }
                        let res = match method {
                            PromoteMethod::First => v[idxs[0]],
                            PromoteMethod::Sum => idxs.iter().map(|&i| v[i]).sum(),
                            PromoteMethod::Average => {
                                idxs.iter().map(|&i| v[i]).sum::<Vec3>() / idxs.len() as f32
                            }
                            PromoteMethod::Min => idxs
                                .iter()
                                .map(|&i| v[i])
                                .fold(Vec3::splat(f32::INFINITY), Vec3::min),
                            PromoteMethod::Max => idxs
                                .iter()
                                .map(|&i| v[i])
                                .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max),
                        };
                        if is_normal && method == PromoteMethod::Average {
                            res.normalize_or_zero()
                        } else {
                            res
                        }
                    })
                    .collect(),
            )
        }
        (AttributeColumn::Vec4(v), AttributeValue::Vec4(d)) => {
            let dv = Vec4::from_array(d);
            AttributeColumn::from_vec4(
                contributors
                    .iter()
                    .map(|idxs| {
                        if idxs.is_empty() {
                            return dv;
                        }
                        match method {
                            PromoteMethod::First => v[idxs[0]],
                            PromoteMethod::Sum => idxs.iter().map(|&i| v[i]).sum(),
                            PromoteMethod::Average => {
                                idxs.iter().map(|&i| v[i]).sum::<Vec4>() / idxs.len() as f32
                            }
                            PromoteMethod::Min => idxs
                                .iter()
                                .map(|&i| v[i])
                                .fold(Vec4::splat(f32::INFINITY), Vec4::min),
                            PromoteMethod::Max => idxs
                                .iter()
                                .map(|&i| v[i])
                                .fold(Vec4::splat(f32::NEG_INFINITY), Vec4::max),
                        }
                    })
                    .collect(),
            )
        }
        (AttributeColumn::Quat(v), AttributeValue::Quat(d)) => {
            let dq = Quat::from_array(d);
            AttributeColumn::from_quat(
                contributors
                    .iter()
                    .map(|idxs| {
                        if idxs.is_empty() {
                            return dq;
                        }
                        if method == PromoteMethod::First || idxs.len() == 1 {
                            return v[idxs[0]];
                        }
                        let ref_q = v[idxs[0]];
                        let mut sum = Vec4::ZERO;
                        for &i in idxs {
                            let qi = v[i];
                            let aligned = if ref_q.dot(qi) < 0.0 { -qi } else { qi };
                            sum += Vec4::from_array(aligned.to_array());
                        }
                        if sum.length_squared() > 1e-12 {
                            Quat::from_array(sum.normalize().to_array())
                        } else {
                            ref_q
                        }
                    })
                    .collect(),
            )
        }
        (AttributeColumn::String(v), AttributeValue::String(d)) => AttributeColumn::from_strings(
            contributors
                .iter()
                .map(|idxs| {
                    if idxs.is_empty() {
                        return d.clone();
                    }
                    match method {
                        PromoteMethod::Min => idxs.iter().map(|&i| &v[i]).min().unwrap().clone(),
                        PromoteMethod::Max => idxs.iter().map(|&i| &v[i]).max().unwrap().clone(),
                        _ => v[idxs[0]].clone(),
                    }
                })
                .collect(),
        ),
        _ => unreachable!(),
    }
}
