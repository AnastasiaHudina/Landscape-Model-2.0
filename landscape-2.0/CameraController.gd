extends Camera3D

@export var terrain_generator: TerrainGenerator
@export var speed: float = 15.0
@export var height_offset: float = 2.0
@export var mouse_sensitivity: float = 0.002

var yaw: float = 0.0
var pitch: float = 0.0
var is_rotating: bool = false

func _ready():
	# Не захватываем мышь автоматически — ждём клика
	Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)

func _input(event):
	# Обработка нажатия/отпускания левой кнопки мыши
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		if event.pressed:
			is_rotating = true
			Input.set_mouse_mode(Input.MOUSE_MODE_CAPTURED)  # скрываем курсор и захватываем
		else:
			is_rotating = false
			Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)   # показываем курсор

	# Вращение только если зажата ЛКМ
	if event is InputEventMouseMotion and is_rotating:
		yaw -= event.relative.x * mouse_sensitivity
		pitch -= event.relative.y * mouse_sensitivity
		pitch = clamp(pitch, -1.5, 1.5)  # ограничиваем, чтобы не перевернуться

func _process(delta):
	# Векторы направления (локальные оси камеры)
	var forward = -transform.basis.z
	var right = transform.basis.x

	# Движение
	var move_vec = Vector3.ZERO
	if Input.is_key_pressed(KEY_W):
		move_vec += forward
	if Input.is_key_pressed(KEY_S):
		move_vec -= forward
	if Input.is_key_pressed(KEY_A):
		move_vec -= right
	if Input.is_key_pressed(KEY_D):
		move_vec += right

	if Input.is_key_pressed(KEY_Q):
		height_offset += speed * delta
	if Input.is_key_pressed(KEY_E):
		height_offset -= speed * delta
		height_offset = max(height_offset, 0.1)

	if move_vec.length() > 0.001:
		move_vec = move_vec.normalized() * speed * delta
		position.x += move_vec.x
		position.z += move_vec.z

	# Поворот
	transform.basis = Basis.IDENTITY
	rotate_y(yaw)
	rotate_object_local(Vector3.RIGHT, pitch)

	# Высота над поверхностью
	if terrain_generator:
		var h = terrain_generator.get_height_at(position.x, position.z)
		position.y = h + height_offset
