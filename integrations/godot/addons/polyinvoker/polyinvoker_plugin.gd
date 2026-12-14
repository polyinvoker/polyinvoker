@tool
extends EditorPlugin

## PolyInvoker Godot 4 EditorPlugin:
## 1. Registers `PolyInvokerInstancingExt` so `EXT_mesh_gpu_instancing` `.glb` files
##    import directly as native `MultiMeshInstance3D` nodes.
## 2. Adds a `Project -> Tools -> PolyInvoker: Compile .toml Recipe...` command that runs
##    `polyi eval --target godot --gpu-instancing` and refreshes Godot's Resource FileSystem.

const SETTING_CLI := "polyinvoker/cli_path"
const SETTING_GPU_INSTANCING := "polyinvoker/gpu_instancing"
const TOOL_MENU_LABEL := "PolyInvoker: Compile .toml Recipe..."

var _instancing_ext: PolyInvokerInstancingExt
var _file_dialog: EditorFileDialog


func _enter_tree() -> void:
	_ensure_editor_setting(SETTING_CLI, "polyi")
	_ensure_editor_setting(SETTING_GPU_INSTANCING, true)

	_instancing_ext = PolyInvokerInstancingExt.new()
	GLTFDocument.register_gltf_document_extension(_instancing_ext, true)

	add_tool_menu_item(TOOL_MENU_LABEL, _on_open_compile_dialog)

	_file_dialog = EditorFileDialog.new()
	_file_dialog.file_mode = EditorFileDialog.FILE_MODE_OPEN_FILE
	_file_dialog.access = EditorFileDialog.ACCESS_RESOURCES
	_file_dialog.title = "Select PolyInvoker .toml Recipe to Compile"
	_file_dialog.add_filter("*.toml ; PolyInvoker Graph IR Recipe")
	_file_dialog.file_selected.connect(_on_recipe_selected)
	get_editor_interface().get_base_control().add_child(_file_dialog)


func _exit_tree() -> void:
	remove_tool_menu_item(TOOL_MENU_LABEL)
	if _file_dialog:
		_file_dialog.queue_free()
		_file_dialog = null
	if _instancing_ext:
		GLTFDocument.unregister_gltf_document_extension(_instancing_ext)
		_instancing_ext = null


func _ensure_editor_setting(key: String, default_val: Variant) -> void:
	var settings := get_editor_interface().get_editor_settings()
	if not settings.has_setting(key):
		settings.set_setting(key, default_val)


func _on_open_compile_dialog() -> void:
	if _file_dialog:
		_file_dialog.popup_centered_ratio(0.6)


func _on_recipe_selected(res_path: String) -> void:
	var settings := get_editor_interface().get_editor_settings()
	var cli := String(settings.get_setting(SETTING_CLI))
	var use_gpu_inst := bool(settings.get_setting(SETTING_GPU_INSTANCING))

	var abs_toml := ProjectSettings.globalize_path(res_path)
	var abs_glb := abs_toml.get_basename() + ".glb"
	var args := PackedStringArray(["eval", abs_toml, "--target", "godot", "--out", abs_glb])
	if use_gpu_inst:
		args.append("--gpu-instancing")

	var output := []
	var rc := OS.execute(cli, args, output, true)
	if rc == 0:
		print("[PolyInvoker] Compiled '%s' -> '%s'" % [res_path, res_path.get_basename() + ".glb"])
		get_editor_interface().get_resource_filesystem().scan()
	else:
		var msg := "\n".join(PackedStringArray(output))
		push_error("[PolyInvoker] CLI failed (exit %d): %s" % [rc, msg])
