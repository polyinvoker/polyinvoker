@tool
class_name PolyInvokerInstancingExt
extends GLTFDocumentExtension

## Bridges PolyInvoker's glTF 2.0 `EXT_mesh_gpu_instancing` nodes
## (`TRANSLATION`, `ROTATION`, `SCALE`, optional `_COLOR_0`) directly into native
## Godot 4 `MultiMeshInstance3D` nodes on `.glb` / `.gltf` import.

const EXT_NAME := "EXT_mesh_gpu_instancing"
const COMP_BYTE := 5120
const COMP_UNSIGNED_BYTE := 5121
const COMP_SHORT := 5122
const COMP_UNSIGNED_SHORT := 5123
const COMP_FLOAT := 5126


func _get_supported_extensions() -> PackedStringArray:
	return PackedStringArray([EXT_NAME])


func _import_node(
	state: GLTFState,
	gltf_node: GLTFNode,
	json: Dictionary,
	node: Node
) -> Error:
	var extensions: Dictionary = json.get("extensions", {})
	if not extensions.has(EXT_NAME):
		return OK
	if gltf_node.mesh < 0:
		return OK

	var inst_ext: Dictionary = extensions[EXT_NAME]
	var attrs: Dictionary = inst_ext.get("attributes", {})
	if attrs.is_empty():
		return OK

	var translations := _read_vec3_accessor(state, int(attrs.get("TRANSLATION", -1)), Vector3.ZERO)
	var rotations := _read_quat_accessor(state, int(attrs.get("ROTATION", -1)))
	var scales := _read_vec3_accessor(state, int(attrs.get("SCALE", -1)), Vector3.ONE)
	var colors := _read_color_accessor(state, int(attrs.get("_COLOR_0", -1)))

	var count := maxi(translations.size(), maxi(rotations.size(), scales.size()))
	if count <= 0:
		return OK

	var gltf_meshes := state.get_meshes()
	if gltf_node.mesh >= gltf_meshes.size():
		return OK
	var imp_mesh: ImporterMesh = gltf_meshes[gltf_node.mesh].mesh
	if imp_mesh == null:
		return OK

	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = not colors.is_empty()
	mm.mesh = imp_mesh.get_mesh()
	mm.instance_count = count

	for i in range(count):
		var pos := translations[i] if i < translations.size() else Vector3.ZERO
		var rot := rotations[i] if i < rotations.size() else Quaternion.IDENTITY
		var scl := scales[i] if i < scales.size() else Vector3.ONE
		var basis := Basis(rot.normalized()).scaled(scl)
		mm.set_instance_transform(i, Transform3D(basis, pos))
		if mm.use_colors:
			var col := colors[i] if i < colors.size() else Color.WHITE
			mm.set_instance_color(i, col)

	# Hide the single-instance fallback mesh on the parent ImporterMeshInstance3D (if created)
	# and attach the hardware-instanced MultiMeshInstance3D directly under it.
	if node is Node3D:
		if node is ImporterMeshInstance3D:
			node.mesh = null
		var mmi := MultiMeshInstance3D.new()
		mmi.name = "%s_MultiMesh" % node.name
		mmi.multimesh = mm
		node.add_child(mmi)

	return OK


func _get_accessor_slice(state: GLTFState, acc_idx: int) -> Dictionary:
	if acc_idx < 0:
		return {}
	var accessors := state.get_accessors()
	if acc_idx >= accessors.size():
		return {}
	var acc: GLTFAccessor = accessors[acc_idx]
	var views := state.get_buffer_views()
	if acc.buffer_view < 0 or acc.buffer_view >= views.size():
		return {}
	var bv: GLTFBufferView = views[acc.buffer_view]
	var buffers := state.get_buffers()
	if bv.buffer < 0 or bv.buffer >= buffers.size():
		return {}
	return {
		"acc": acc,
		"bytes": buffers[bv.buffer] as PackedByteArray,
		"offset": bv.byte_offset + acc.byte_offset,
		"stride": bv.byte_stride,
	}


func _decode_component(bytes: PackedByteArray, ofs: int, comp_type: int, normalized: bool) -> float:
	match comp_type:
		COMP_FLOAT:
			return bytes.decode_float(ofs)
		COMP_SHORT:
			var v := float(bytes.decode_s16(ofs))
			return maxf(v / 32767.0, -1.0) if normalized else v
		COMP_UNSIGNED_SHORT:
			var v := float(bytes.decode_u16(ofs))
			return v / 65535.0 if normalized else v
		COMP_BYTE:
			var v := float(bytes.decode_s8(ofs))
			return maxf(v / 127.0, -1.0) if normalized else v
		COMP_UNSIGNED_BYTE:
			var v := float(bytes.decode_u8(ofs))
			return v / 255.0 if normalized else v
		_:
			return 0.0


func _comp_size(comp_type: int) -> int:
	match comp_type:
		COMP_FLOAT:
			return 4
		COMP_SHORT, COMP_UNSIGNED_SHORT:
			return 2
		COMP_BYTE, COMP_UNSIGNED_BYTE:
			return 1
		_:
			return 4


func _read_vec3_accessor(state: GLTFState, acc_idx: int, fallback: Vector3) -> PackedVector3Array:
	var out := PackedVector3Array()
	var info := _get_accessor_slice(state, acc_idx)
	if info.is_empty():
		return out
	var acc: GLTFAccessor = info["acc"]
	var bytes: PackedByteArray = info["bytes"]
	var base: int = info["offset"]
	var cs := _comp_size(acc.component_type)
	var stride: int = info["stride"] if int(info["stride"]) > 0 else cs * 3
	out.resize(acc.count)
	for i in range(acc.count):
		var o := base + i * stride
		var x := _decode_component(bytes, o, acc.component_type, acc.normalized)
		var y := _decode_component(bytes, o + cs, acc.component_type, acc.normalized)
		var z := _decode_component(bytes, o + cs * 2, acc.component_type, acc.normalized)
		out[i] = Vector3(x, y, z) if is_finite(x) and is_finite(y) and is_finite(z) else fallback
	return out


func _read_quat_accessor(state: GLTFState, acc_idx: int) -> Array[Quaternion]:
	var out: Array[Quaternion] = []
	var info := _get_accessor_slice(state, acc_idx)
	if info.is_empty():
		return out
	var acc: GLTFAccessor = info["acc"]
	var bytes: PackedByteArray = info["bytes"]
	var base: int = info["offset"]
	var cs := _comp_size(acc.component_type)
	var stride: int = info["stride"] if int(info["stride"]) > 0 else cs * 4
	out.resize(acc.count)
	for i in range(acc.count):
		var o := base + i * stride
		var q := Quaternion(
			_decode_component(bytes, o, acc.component_type, acc.normalized),
			_decode_component(bytes, o + cs, acc.component_type, acc.normalized),
			_decode_component(bytes, o + cs * 2, acc.component_type, acc.normalized),
			_decode_component(bytes, o + cs * 3, acc.component_type, acc.normalized)
		)
		out[i] = q.normalized() if q.length_squared() > 1e-8 else Quaternion.IDENTITY
	return out


func _read_color_accessor(state: GLTFState, acc_idx: int) -> PackedColorArray:
	var out := PackedColorArray()
	var info := _get_accessor_slice(state, acc_idx)
	if info.is_empty():
		return out
	var acc: GLTFAccessor = info["acc"]
	var bytes: PackedByteArray = info["bytes"]
	var base: int = info["offset"]
	var cs := _comp_size(acc.component_type)
	var comps := 4 if acc.accessor_type == GLTFAccessor.TYPE_VEC4 else 3
	var stride: int = info["stride"] if int(info["stride"]) > 0 else cs * comps
	out.resize(acc.count)
	for i in range(acc.count):
		var o := base + i * stride
		var r := _decode_component(bytes, o, acc.component_type, acc.normalized)
		var g := _decode_component(bytes, o + cs, acc.component_type, acc.normalized)
		var b := _decode_component(bytes, o + cs * 2, acc.component_type, acc.normalized)
		var a := _decode_component(bytes, o + cs * 3, acc.component_type, acc.normalized) if comps == 4 else 1.0
		out[i] = Color(r, g, b, a)
	return out
