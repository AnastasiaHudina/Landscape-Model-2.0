shader_type spatial;
render_mode blend_mix, unshaded;

// Входные данные
uniform sampler2D starData;      // ширина = кол-во звёзд, высота = 3
uniform sampler2D weightsTex;    // 32x17, RF
uniform float time;
uniform float gain = 2.0;
uniform float maxLuminance = 1.0;
uniform float sigmaMin = 0.35;
uniform float sigmaMax = 0.65;

// Чтение веса по индексу
float get_weight(int idx) {
    ivec2 coord = ivec2(idx % 32, idx / 32);
    return texelFetch(weightsTex, coord, 0).r;
}

void vertex() {
    int starIdx = VERTEX_ID;

    vec4 row0 = texelFetch(starData, ivec2(starIdx, 0), 0);
    vec4 row1 = texelFetch(starData, ivec2(starIdx, 1), 0);
    vec4 row2 = texelFetch(starData, ivec2(starIdx, 2), 0);

    float x         = row0.r;
    float y         = row0.g;
    float f1        = row0.b;
    float ph1       = row0.a;
    float f2        = row1.r;
    float ph2       = row1.g;
    float luminance = row1.b;   // уже умножено на 1.5
    float area      = row1.a;
    vec3 starColor  = row2.rgb;

    // MLP часть
    float sin1 = sin(2.0 * 3.14159265 * f1 * time + ph1);
    float cos1 = cos(2.0 * 3.14159265 * f1 * time + ph1);
    float sin2 = sin(2.0 * 3.14159265 * f2 * time + ph2);
    float cos2 = cos(2.0 * 3.14159265 * f2 * time + ph2);
    float base = luminance;
    float area_f = area;

    float input[6] = float[6](sin1, cos1, sin2, cos2, base, area_f);

    float mean[6];
    float scale[6];
    for (int i = 0; i < 6; i++) {
        mean[i] = get_weight(513 + i);
        scale[i] = get_weight(519 + i);
    }

    float norm[6];
    for (int i = 0; i < 6; i++) {
        norm[i] = (input[i] - mean[i]) / scale[i];
    }

    float hidden[64];
    for (int j = 0; j < 64; j++) {
        float sum = 0.0;
        for (int i = 0; i < 6; i++) {
            sum += norm[i] * get_weight(j * 6 + i);
        }
        sum += get_weight(384 + j);
        hidden[j] = max(0.0, sum);
    }

    float brightness = 0.0;
    for (int j = 0; j < 64; j++) {
        brightness += hidden[j] * get_weight(448 + j);
    }
    brightness += get_weight(512);
    brightness = max(0.0, brightness);

    // Гамма-коррекция (как в Python: brightness ** 0.5)
    brightness = pow(brightness, 0.5);
    brightness = clamp(brightness * gain, 0.0, 1.0);

    // Передаём цвет и яркость во фрагментный шейдер
    COLOR = vec4(starColor, brightness);

    // Вычисление POINT_SIZE по логике Python
    float lum_norm = luminance / maxLuminance;       // нормируем по максимальной яркости
    float area_norm = (area - 1.0) / 4.0;            // как в Python: (area - 1) / 4.0
    float mix = 0.5 * area_norm + 0.5 * lum_norm;
    float sigma = sigmaMin + (sigmaMax - sigmaMin) * mix;
    float radius = 3.0 * sigma + 1.0;                // как в Python: int(3*sigma + 1)
    //POINT_SIZE = 2.0 * radius;                       // диаметр пятна (в пикселях)
	//POINT_SIZE = clamp(POINT_SIZE, 1.0, 6.0);   // ограничиваем максимум 6 пикселей
	
	// НЕ РАБОТАЕТ (ТОРМОЗИТ), ПОЭТОМУ:
	POINT_SIZE = 1.0;
}

void fragment() {
    vec2 center = POINT_COORD - 0.5;
    float dist = length(center);
    if (dist > 0.5) discard;

    float sigma = 25.0;   // подобрать для мягкости
    float alpha = exp(-dist * dist * sigma);

    float brightness = COLOR.a;
    vec3 color = COLOR.rgb * brightness;

    ALBEDO = color;
    ALPHA = alpha * brightness;
}