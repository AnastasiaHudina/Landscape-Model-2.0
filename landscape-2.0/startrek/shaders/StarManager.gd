extends Node3D

# Пути к файлам
const CSV_PATH = "res://startrek/data/stars_qwantani.csv"
const WEIGHTS_PATH = "res://startrek/data/weights_texture.raw"
const SHADER_PATH = "res://startrek/shaders/star_shader.gdshader"

# Размеры HDR (из Python-скрипта, где RESIZE_SCALE = 1.0)
const HDR_WIDTH = 2048.0
const HDR_HEIGHT = 1024.0

# Настройки
const RADIUS = 1000.0
const GAIN = 2.0
const TIME_SCALE = 1.0

var star_data = []
var star_texture: ImageTexture
var weights_texture: ImageTexture
var star_mesh: Mesh
var material: ShaderMaterial
var mesh_instance: MeshInstance3D
var elapsed_time: float = 0.0


func _ready():
	star_data = load_stars_from_csv(CSV_PATH)
	if star_data.is_empty():
		push_error("Не удалось загрузить звёзды из CSV")
		return
	print("Загружено звёзд: ", star_data.size())

	star_texture = create_star_texture(star_data)
	if star_texture == null:
		push_error("Не удалось создать текстуру звёзд")
		return

	weights_texture = load_weights_texture(WEIGHTS_PATH)
	if weights_texture == null:
		push_error("Не удалось загрузить веса MLP")
		return

	star_mesh = create_star_mesh(star_data, RADIUS)
	if star_mesh == null:
		push_error("Не удалось создать меш звёзд")
		return

	material = create_shader_material(star_texture, weights_texture, GAIN)
	if material == null:
		push_error("Не удалось создать материал")
		return

	mesh_instance = MeshInstance3D.new()
	mesh_instance.mesh = star_mesh
	mesh_instance.material_override = material
	add_child(mesh_instance)

	print("Звёзды успешно созданы!")


func load_stars_from_csv(csv_path: String) -> Array:
	var file = FileAccess.open(csv_path, FileAccess.READ)
	if file == null:
		push_error("Не удалось открыть CSV: ", csv_path)
		return []

	var lines = file.get_as_text().split("\n")
	file.close()
	if lines.size() < 2:
		push_error("CSV пуст")
		return []

	var data = []
	for i in range(1, lines.size()):
		var line = lines[i].strip_edges()
		if line == "":
			continue
		var parts = line.split(",")
		if parts.size() < 7:
			continue
		var x = float(parts[0])
		var y = float(parts[1])
		var area = float(parts[2])
		var luminance = float(parts[3])
		var R = float(parts[4])
		var G = float(parts[5])
		var B = float(parts[6])

		# Нормализуем координаты на реальные размеры HDR
		var norm_x = x / HDR_WIDTH
		var norm_y = y / HDR_HEIGHT

		# Отсечение горизонта (как в Python) – оставляем только верхние 45%  #именно 45!!
		if norm_y > 0.45:
			continue

		var seed = int(x * 10000 + y * 1000)
		var rng = RandomNumberGenerator.new()
		rng.seed = seed

		var f1 = rng.randf_range(0.8, 1.5)
		var f2 = rng.randf_range(0.2, 0.5)
		var ph1 = rng.randf_range(0.0, 2.0 * PI)
		var ph2 = rng.randf_range(0.0, 2.0 * PI)

		var scaled_luminance = luminance * 1.5

		var color_choice = rng.randf()
		var star_color: Vector3
		if color_choice < 0.30:
			star_color = Vector3(0.7, 0.8, 1.0)
		elif color_choice < 0.50:
			star_color = Vector3(1.0, 0.8, 0.5)
		else:
			star_color = Vector3(1.0, 1.0, 1.0)

		data.append({
			"x": norm_x,
			"y": norm_y,
			"f1": f1,
			"ph1": ph1,
			"f2": f2,
			"ph2": ph2,
			"luminance": scaled_luminance,
			"area": area,
			"color": star_color
		})

	return data


func create_star_texture(stars: Array) -> ImageTexture:
	var num_stars = stars.size()
	if num_stars == 0:
		return null

	var image = Image.create(num_stars, 3, false, Image.FORMAT_RGBAF)
	if image == null:
		push_error("Не удалось создать Image")
		return null

	for i in range(num_stars):
		var s = stars[i]
		image.set_pixel(i, 0, Color(s.x, s.y, s.f1, s.ph1))
		image.set_pixel(i, 1, Color(s.f2, s.ph2, s.luminance, s.area))
		image.set_pixel(i, 2, Color(s.color.x, s.color.y, s.color.z, 1.0))

	var tex = ImageTexture.create_from_image(image)
	return tex


func load_weights_texture(path: String) -> ImageTexture:
	var file = FileAccess.open(path, FileAccess.READ)
	if file == null:
		push_error("Не удалось открыть файл весов: ", path)
		return null

	var bytes = file.get_buffer(file.get_length())
	file.close()

	var image = Image.create_from_data(32, 17, false, Image.FORMAT_RF, bytes)
	if image == null:
		push_error("Не удалось создать Image из данных")
		return null

	var tex = ImageTexture.create_from_image(image)
	return tex


func create_star_mesh(stars: Array, radius: float) -> Mesh:
	var points = PackedVector3Array()
	points.resize(stars.size())

	for i in range(stars.size()):
		var s = stars[i]
		var theta = s.x * 2.0 * PI
		var phi = s.y * PI
		var pos = Vector3(
			radius * sin(phi) * cos(theta),
			radius * cos(phi),
			radius * sin(phi) * sin(theta))
		
		# другой вариант
		#var phi = (s.x - 0.5) * 2.0 * PI   # азимутальный угол
		#var theta = s.y * PI               # полярный угол
		#var pos = Vector3(
		#	radius * sin(theta) * cos(phi),
		#	radius * cos(theta),
		#	radius * sin(theta) * sin(phi))
		
		points[i] = pos

	var arrays = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = points

	var mesh = ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)
	return mesh


func create_shader_material(star_tex: ImageTexture, weights_tex: ImageTexture, gain: float) -> ShaderMaterial:
	var shader = load(SHADER_PATH)
	if shader == null:
		push_error("Не удалось загрузить шейдер: ", SHADER_PATH)
		return null

	var mat = ShaderMaterial.new()
	mat.shader = shader
	mat.set_shader_parameter("starData", star_tex)
	mat.set_shader_parameter("weightsTex", weights_tex)
	mat.set_shader_parameter("gain", gain)
	mat.set_shader_parameter("time", 0.0)

	var max_lum = 0.0
	for s in star_data:
		if s.luminance > max_lum:
			max_lum = s.luminance
	mat.set_shader_parameter("maxLuminance", max_lum)
	mat.set_shader_parameter("sigmaMin", 0.35)
	mat.set_shader_parameter("sigmaMax", 0.65)

	return mat


func _process(delta):
	elapsed_time += delta * TIME_SCALE
	if material != null:
		material.set_shader_parameter("time", elapsed_time)
