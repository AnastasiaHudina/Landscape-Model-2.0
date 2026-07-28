class_name TerrainGenerator
extends MeshInstance3D

# ---- Настройки ландшафта ----
@export var heightmap_path: String = "res://landscape/Terrain003_2K.exr"
@export var terrain_width: float = 200.0
@export var terrain_depth: float = 250.0
@export var height_scale: float = 35.0
@export var step: int = 4

var heightmap_data: PackedFloat32Array = []
var heightmap_width: int = 0
var heightmap_height: int = 0

func _ready():
	generate_terrain()

func generate_terrain():
	# 1. Загрузка EXR
	var image = Image.new()
	var err = image.load(heightmap_path)
	if err != OK:
		push_error("Не удалось загрузить EXR по пути: ", heightmap_path)
		push_error("Код ошибки: ", err)
		return
	if image.is_empty():
		push_error("Изображение пустое")
		return

	image.convert(Image.FORMAT_RF)
	var w = image.get_width()
	var h = image.get_height()
	if w == 0 or h == 0:
		push_error("Некорректный размер изображения")
		return

	heightmap_width = w
	heightmap_height = h

	# 2. Сохраняем высоты в массив
	var data = image.get_data()
	heightmap_data.resize(w * h)
	
	for y in range(h):
		var invert_y = (h - 1) - y
		var row_offset = invert_y * w * 4 # Смещение на нужную строку в байтах
		for x in range(w):
			var pixel_offset = row_offset + (x * 4)
			heightmap_data[y * w + x] = data.decode_float(pixel_offset)

	# 3. Вычисляем реальные min/max высот в мировых координатах
	if heightmap_data.is_empty():
		push_error("Нет данных высот")
		return

	# Находим min/max
	var min_h_val = heightmap_data[0]
	var max_h_val = heightmap_data[0]
	for val in heightmap_data:
		if val < min_h_val:
			min_h_val = val
		if val > max_h_val:
			max_h_val = val

	var min_h = min_h_val * height_scale
	var max_h = max_h_val * height_scale
	print("Диапазон высот: ", min_h, " - ", max_h)

	# 4. Строим сетку
	var grid_x = floori(float(w) / step)
	var grid_z = floori(float(h) / step)
	if grid_x < 2 or grid_z < 2:
		push_error("Слишком маленькая сетка")
		return

	var vertices = PackedVector3Array()
	var uvs = PackedVector2Array()

	for z in range(grid_z):
		for x in range(grid_x):
			var px = x * step
			var pz = z * step # Прямой ход, массив уже отражен
			var h_val = heightmap_data[pz * w + px]
			var wx = (float(x) / (grid_x - 1) - 0.5) * terrain_width
			var wz = (float(z) / (grid_z - 1) - 0.5) * terrain_depth
			var wy = h_val * height_scale
			vertices.append(Vector3(wx, wy, wz))
			uvs.append(Vector2(float(x) / (grid_x - 1), 1.0 - float(z) / (grid_z - 1)))

	# ---- ИСПОЛЬЗУЕМ SURFACETOOL (ЗАМЕНА БЛОКОВ 5, 6 и 7) ----
	var st = SurfaceTool.new()
	st.set_custom_format(0, SurfaceTool.CUSTOM_RGBA_FLOAT) # Гарантирует правильный формат вершин для нормалей
	st.begin(Mesh.PRIMITIVE_TRIANGLES)


	# Автоматически строим полигоны с правильным направлением (против часовой стрелки)
	for z in range(grid_z - 1):
		for x in range(grid_x - 1):
			var i0 = z * grid_x + x
			var i1 = z * grid_x + x + 1
			var i2 = (z + 1) * grid_x + x
			var i3 = (z + 1) * grid_x + x + 1
			
			# Первый треугольник
			st.set_uv(uvs[i0]); st.add_vertex(vertices[i0])
			st.set_uv(uvs[i1]); st.add_vertex(vertices[i1])
			st.set_uv(uvs[i2]); st.add_vertex(vertices[i2])
			
			# Второй треугольник (порядок i1 -> i3 -> i2 исправляет вывернутые нормали)
			st.set_uv(uvs[i1]); st.add_vertex(vertices[i1])
			st.set_uv(uvs[i3]); st.add_vertex(vertices[i3])
			st.set_uv(uvs[i2]); st.add_vertex(vertices[i2])

	# Генерируем идеальные нормали и касательные (тангенсы) средствами движка
	st.generate_normals()
	st.generate_tangents()

	# Передаем готовый меш в MeshInstance3D
	self.mesh = st.commit()

	print("Ландшафт создан! Вершин: ", vertices.size())

# Функция для камеры (исправлена под развернутую ось Z)
func get_height_at(world_x: float, world_z: float) -> float:
	if heightmap_data.is_empty():
		return 0.0

	var half_w = terrain_width * 0.5
	var half_d = terrain_depth * 0.5
	var u = (world_x + half_w) / terrain_width
	
	var v = (world_z + half_d) / terrain_depth
	
	u = clamp(u, 0.0, 1.0)
	v = clamp(v, 0.0, 1.0)

	var px = u * (heightmap_width - 1)
	var py = v * (heightmap_height - 1)
	var ix = floor(px)
	var iy = floor(py)
	var fx = px - ix
	var fy = py - iy
	var ix1 = min(ix + 1, heightmap_width - 1)
	var iy1 = min(iy + 1, heightmap_height - 1)

	var idx00 = iy * heightmap_width + ix
	var idx10 = iy * heightmap_width + ix1
	var idx01 = iy1 * heightmap_width + ix
	var idx11 = iy1 * heightmap_width + ix1

	var h00 = heightmap_data[idx00]
	var h10 = heightmap_data[idx10]
	var h01 = heightmap_data[idx01]
	var h11 = heightmap_data[idx11]

	var h0 = lerp(h00, h10, fx)
	var h1 = lerp(h01, h11, fx)
	var h = lerp(h0, h1, fy)
	return h * height_scale
