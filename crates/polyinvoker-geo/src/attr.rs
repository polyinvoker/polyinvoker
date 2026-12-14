use std::sync::Arc;

use glam::{Quat, Vec2, Vec3, Vec4};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::GeoError;
use crate::hash::ContentHasher;

/// Four attribute domains aligned with Houdini's Geometry Spreadsheet.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AttributeDomain {
    #[serde(alias = "pt", alias = "points")]
    Point,
    #[serde(alias = "vtx", alias = "vertices")]
    Vertex,
    #[serde(alias = "prim", alias = "primitives")]
    Primitive,
    #[serde(alias = "global")]
    Detail,
}

impl AttributeDomain {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Vertex => "vertex",
            Self::Primitive => "primitive",
            Self::Detail => "detail",
        }
    }
}

/// Element data type of an [`AttributeColumn`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AttributeType {
    F32,
    I32,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Quat,
    String,
}

/// Scalar/vector single-element value for defaults, detail queries, and attribute creation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum AttributeValue {
    F32(f32),
    I32(i32),
    Bool(bool),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Quat([f32; 4]),
    String(String),
}

impl AttributeValue {
    pub fn data_type(&self) -> AttributeType {
        match self {
            Self::F32(_) => AttributeType::F32,
            Self::I32(_) => AttributeType::I32,
            Self::Bool(_) => AttributeType::Bool,
            Self::Vec2(_) => AttributeType::Vec2,
            Self::Vec3(_) => AttributeType::Vec3,
            Self::Vec4(_) => AttributeType::Vec4,
            Self::Quat(_) => AttributeType::Quat,
            Self::String(_) => AttributeType::String,
        }
    }

    /// Returns Houdini-style semantic defaults (e.g. `Cd` = white, `pscale` = 1.0, `orient` = identity).
    pub fn semantic_default(attr_type: AttributeType, attr_name: &str) -> Self {
        match attr_type {
            AttributeType::F32 => match attr_name {
                "pscale" | "Alpha" | "alpha" | "weight" => Self::F32(1.0),
                _ => Self::F32(0.0),
            },
            AttributeType::I32 => Self::I32(0),
            AttributeType::Bool => Self::Bool(false),
            AttributeType::Vec2 => Self::Vec2([0.0, 0.0]),
            AttributeType::Vec3 => match attr_name {
                "Cd" | "scale" => Self::Vec3([1.0, 1.0, 1.0]),
                "up" => Self::Vec3([0.0, 1.0, 0.0]),
                _ => Self::Vec3([0.0, 0.0, 0.0]),
            },
            AttributeType::Vec4 => Self::Vec4([0.0, 0.0, 0.0, 0.0]),
            AttributeType::Quat => Self::Quat(Quat::IDENTITY.to_array()),
            AttributeType::String => Self::String(String::new()),
        }
    }
}

/// Copy-on-Write (CoW) Struct-of-Arrays attribute column backed by [`Arc<Vec<T>>`].
#[derive(Debug, Clone, PartialEq)]
pub enum AttributeColumn {
    F32(Arc<Vec<f32>>),
    I32(Arc<Vec<i32>>),
    Bool(Arc<Vec<bool>>),
    Vec2(Arc<Vec<Vec2>>),
    Vec3(Arc<Vec<Vec3>>),
    Vec4(Arc<Vec<Vec4>>),
    Quat(Arc<Vec<Quat>>),
    String(Arc<Vec<String>>),
}

#[inline]
fn hash_f32_canonical(hasher: &mut ContentHasher, v: f32) {
    let bits = if v == 0.0 {
        0.0f32.to_bits()
    } else if v.is_nan() {
        0x7fc0_0000u32
    } else {
        v.to_bits()
    };
    hasher.update(&bits.to_le_bytes());
}

impl AttributeColumn {
    pub fn from_f32(v: Vec<f32>) -> Self {
        Self::F32(Arc::new(v))
    }

    pub fn from_i32(v: Vec<i32>) -> Self {
        Self::I32(Arc::new(v))
    }

    pub fn from_bool(v: Vec<bool>) -> Self {
        Self::Bool(Arc::new(v))
    }

    pub fn from_vec2(v: Vec<Vec2>) -> Self {
        Self::Vec2(Arc::new(v))
    }

    pub fn from_vec3(v: Vec<Vec3>) -> Self {
        Self::Vec3(Arc::new(v))
    }

    pub fn from_vec4(v: Vec<Vec4>) -> Self {
        Self::Vec4(Arc::new(v))
    }

    pub fn from_quat(v: Vec<Quat>) -> Self {
        Self::Quat(Arc::new(v))
    }

    pub fn from_strings(v: Vec<String>) -> Self {
        Self::String(Arc::new(v))
    }

    pub fn filled_value(val: &AttributeValue, len: usize) -> Self {
        match val {
            AttributeValue::F32(v) => Self::from_f32(vec![*v; len]),
            AttributeValue::I32(v) => Self::from_i32(vec![*v; len]),
            AttributeValue::Bool(v) => Self::from_bool(vec![*v; len]),
            AttributeValue::Vec2(v) => Self::from_vec2(vec![Vec2::from_array(*v); len]),
            AttributeValue::Vec3(v) => Self::from_vec3(vec![Vec3::from_array(*v); len]),
            AttributeValue::Vec4(v) => Self::from_vec4(vec![Vec4::from_array(*v); len]),
            AttributeValue::Quat(v) => Self::from_quat(vec![Quat::from_array(*v); len]),
            AttributeValue::String(v) => Self::from_strings(vec![v.clone(); len]),
        }
    }

    pub fn filled_default(attr_type: AttributeType, attr_name: &str, len: usize) -> Self {
        let def = AttributeValue::semantic_default(attr_type, attr_name);
        Self::filled_value(&def, len)
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Vec2(v) => v.len(),
            Self::Vec3(v) => v.len(),
            Self::Vec4(v) => v.len(),
            Self::Quat(v) => v.len(),
            Self::String(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Estimates the heap memory footprint (in bytes) of this column's backing buffer.
    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * std::mem::size_of::<f32>(),
            Self::I32(v) => v.len() * std::mem::size_of::<i32>(),
            Self::Bool(v) => v.len() * std::mem::size_of::<bool>(),
            Self::Vec2(v) => v.len() * std::mem::size_of::<Vec2>(),
            Self::Vec3(v) => v.len() * std::mem::size_of::<Vec3>(),
            Self::Vec4(v) => v.len() * std::mem::size_of::<Vec4>(),
            Self::Quat(v) => v.len() * std::mem::size_of::<Quat>(),
            Self::String(v) => {
                v.len() * std::mem::size_of::<String>()
                    + v.iter().map(|s| s.capacity()).sum::<usize>()
            }
        }
    }

    pub fn data_type(&self) -> AttributeType {
        match self {
            Self::F32(_) => AttributeType::F32,
            Self::I32(_) => AttributeType::I32,
            Self::Bool(_) => AttributeType::Bool,
            Self::Vec2(_) => AttributeType::Vec2,
            Self::Vec3(_) => AttributeType::Vec3,
            Self::Vec4(_) => AttributeType::Vec4,
            Self::Quat(_) => AttributeType::Quat,
            Self::String(_) => AttributeType::String,
        }
    }

    /// Returns the underlying buffer pointer address for testing CoW sharing.
    pub fn arc_data_ptr(&self) -> usize {
        match self {
            Self::F32(v) => Arc::as_ptr(v) as usize,
            Self::I32(v) => Arc::as_ptr(v) as usize,
            Self::Bool(v) => Arc::as_ptr(v) as usize,
            Self::Vec2(v) => Arc::as_ptr(v) as usize,
            Self::Vec3(v) => Arc::as_ptr(v) as usize,
            Self::Vec4(v) => Arc::as_ptr(v) as usize,
            Self::Quat(v) => Arc::as_ptr(v) as usize,
            Self::String(v) => Arc::as_ptr(v) as usize,
        }
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<&[i32]> {
        match self {
            Self::I32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<&[bool]> {
        match self {
            Self::Bool(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_vec2(&self) -> Option<&[Vec2]> {
        match self {
            Self::Vec2(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_vec3(&self) -> Option<&[Vec3]> {
        match self {
            Self::Vec3(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_vec4(&self) -> Option<&[Vec4]> {
        match self {
            Self::Vec4(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_quat(&self) -> Option<&[Quat]> {
        match self {
            Self::Quat(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::String(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn make_mut_f32(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::F32(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn make_mut_i32(&mut self) -> Option<&mut [i32]> {
        match self {
            Self::I32(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn make_mut_bool(&mut self) -> Option<&mut [bool]> {
        match self {
            Self::Bool(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn make_mut_vec2(&mut self) -> Option<&mut [Vec2]> {
        match self {
            Self::Vec2(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn make_mut_vec3(&mut self) -> Option<&mut [Vec3]> {
        match self {
            Self::Vec3(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn make_mut_vec4(&mut self) -> Option<&mut [Vec4]> {
        match self {
            Self::Vec4(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn make_mut_quat(&mut self) -> Option<&mut [Quat]> {
        match self {
            Self::Quat(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn make_mut_strings(&mut self) -> Option<&mut [String]> {
        match self {
            Self::String(v) => Some(Arc::make_mut(v).as_mut_slice()),
            _ => None,
        }
    }

    pub fn get_value(&self, idx: usize) -> Option<AttributeValue> {
        match self {
            Self::F32(v) => v.get(idx).copied().map(AttributeValue::F32),
            Self::I32(v) => v.get(idx).copied().map(AttributeValue::I32),
            Self::Bool(v) => v.get(idx).copied().map(AttributeValue::Bool),
            Self::Vec2(v) => v.get(idx).map(|x| AttributeValue::Vec2(x.to_array())),
            Self::Vec3(v) => v.get(idx).map(|x| AttributeValue::Vec3(x.to_array())),
            Self::Vec4(v) => v.get(idx).map(|x| AttributeValue::Vec4(x.to_array())),
            Self::Quat(v) => v.get(idx).map(|x| AttributeValue::Quat(x.to_array())),
            Self::String(v) => v.get(idx).cloned().map(AttributeValue::String),
        }
    }

    pub fn extend_from(&mut self, attr_name: &str, other: &Self) -> Result<(), GeoError> {
        let expected = self.data_type();
        let actual = other.data_type();
        if expected != actual {
            return Err(GeoError::AttributeTypeMismatch {
                name: attr_name.to_string(),
                expected,
                actual,
            });
        }
        match (self, other) {
            (Self::F32(a), Self::F32(b)) => Arc::make_mut(a).extend_from_slice(b),
            (Self::I32(a), Self::I32(b)) => Arc::make_mut(a).extend_from_slice(b),
            (Self::Bool(a), Self::Bool(b)) => Arc::make_mut(a).extend_from_slice(b),
            (Self::Vec2(a), Self::Vec2(b)) => Arc::make_mut(a).extend_from_slice(b),
            (Self::Vec3(a), Self::Vec3(b)) => Arc::make_mut(a).extend_from_slice(b),
            (Self::Vec4(a), Self::Vec4(b)) => Arc::make_mut(a).extend_from_slice(b),
            (Self::Quat(a), Self::Quat(b)) => Arc::make_mut(a).extend_from_slice(b),
            (Self::String(a), Self::String(b)) => Arc::make_mut(a).extend(b.iter().cloned()),
            _ => unreachable!(),
        }
        Ok(())
    }

    pub fn extend_default(&mut self, attr_name: &str, count: usize) {
        if count == 0 {
            return;
        }
        let def = AttributeValue::semantic_default(self.data_type(), attr_name);
        match (self, def) {
            (Self::F32(a), AttributeValue::F32(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, v);
            }
            (Self::I32(a), AttributeValue::I32(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, v);
            }
            (Self::Bool(a), AttributeValue::Bool(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, v);
            }
            (Self::Vec2(a), AttributeValue::Vec2(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, Vec2::from_array(v));
            }
            (Self::Vec3(a), AttributeValue::Vec3(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, Vec3::from_array(v));
            }
            (Self::Vec4(a), AttributeValue::Vec4(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, Vec4::from_array(v));
            }
            (Self::Quat(a), AttributeValue::Quat(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, Quat::from_array(v));
            }
            (Self::String(a), AttributeValue::String(v)) => {
                let vec = Arc::make_mut(a);
                vec.resize(vec.len() + count, v);
            }
            _ => unreachable!(),
        }
    }

    /// Creates a new column by gathering elements at `indices`.
    pub fn gather(&self, indices: &[usize]) -> Self {
        match self {
            Self::F32(v) => Self::from_f32(indices.iter().map(|&i| v[i]).collect()),
            Self::I32(v) => Self::from_i32(indices.iter().map(|&i| v[i]).collect()),
            Self::Bool(v) => Self::from_bool(indices.iter().map(|&i| v[i]).collect()),
            Self::Vec2(v) => Self::from_vec2(indices.iter().map(|&i| v[i]).collect()),
            Self::Vec3(v) => Self::from_vec3(indices.iter().map(|&i| v[i]).collect()),
            Self::Vec4(v) => Self::from_vec4(indices.iter().map(|&i| v[i]).collect()),
            Self::Quat(v) => Self::from_quat(indices.iter().map(|&i| v[i]).collect()),
            Self::String(v) => Self::from_strings(indices.iter().map(|&i| v[i].clone()).collect()),
        }
    }

    pub fn has_non_finite(&self) -> bool {
        match self {
            Self::F32(v) => v.iter().any(|x| !x.is_finite()),
            Self::Vec2(v) => v.iter().any(|x| !x.is_finite()),
            Self::Vec3(v) => v.iter().any(|x| !x.is_finite()),
            Self::Vec4(v) => v.iter().any(|x| !x.is_finite()),
            Self::Quat(v) => v.iter().any(|x| !x.is_finite()),
            Self::I32(_) | Self::Bool(_) | Self::String(_) => false,
        }
    }

    pub fn hash_into(&self, hasher: &mut ContentHasher) {
        hasher.update(&[self.data_type() as u8]);
        hasher.update(&(self.len() as u64).to_le_bytes());
        match self {
            Self::F32(v) => {
                for &x in v.iter() {
                    hash_f32_canonical(hasher, x);
                }
            }
            Self::I32(v) => {
                for &x in v.iter() {
                    hasher.update(&x.to_le_bytes());
                }
            }
            Self::Bool(v) => {
                for &x in v.iter() {
                    hasher.update(&[u8::from(x)]);
                }
            }
            Self::Vec2(v) => {
                for x in v.iter() {
                    hash_f32_canonical(hasher, x.x);
                    hash_f32_canonical(hasher, x.y);
                }
            }
            Self::Vec3(v) => {
                for x in v.iter() {
                    hash_f32_canonical(hasher, x.x);
                    hash_f32_canonical(hasher, x.y);
                    hash_f32_canonical(hasher, x.z);
                }
            }
            Self::Vec4(v) => {
                for x in v.iter() {
                    hash_f32_canonical(hasher, x.x);
                    hash_f32_canonical(hasher, x.y);
                    hash_f32_canonical(hasher, x.z);
                    hash_f32_canonical(hasher, x.w);
                }
            }
            Self::Quat(v) => {
                for x in v.iter() {
                    for c in x.to_array() {
                        hash_f32_canonical(hasher, c);
                    }
                }
            }
            Self::String(v) => {
                for s in v.iter() {
                    hasher.update(&(s.len() as u64).to_le_bytes());
                    hasher.update(s.as_bytes());
                }
            }
        }
    }
}
