# Diagnóstico del consumo eléctrico con lógica difusa

**Proyecto U4 · Inteligencia Artificial**
Tecnológico Nacional de México · Campus Culiacán · Ingeniería en Sistemas Computacionales

Aplicación en Python que:

1. **Pronostica** con el modelo preentrenado **Chronos-Bolt Tiny** el consumo agregado de los electrodomésticos (`Appliances`, Wh por intervalo de 10 min) del siguiente intervalo de 10 minutos, a partir de las 144 lecturas previas. Devuelve **P10, P50 y P90**.
2. Compara el pronóstico con el **consumo habitual**: la mediana de la misma franja horaria en los 14 días anteriores.
3. Calcula la **prioridad de verificación (0–100)** con un sistema difuso **Sugeno de orden cero**. Tiene 2 entradas (exceso y amplitud relativa de la banda) y 9 reglas. La fuerza de cada regla se calcula con el mínimo y la salida con el promedio ponderado.
4. Sugiere **acciones de ahorro respaldadas por publicaciones de la CFE**. Para eso usa hechos que el usuario reporta (estado del aparato, ocupación, temperatura del termostato…). Las recomendaciones pueden activarse de forma gradual y la aplicación maneja datos desconocidos.

---

## Datos y modelo

| Recurso | Enlace | Uso |
|---|---|---|
| Chronos-Bolt Tiny | https://huggingface.co/amazon/chronos-bolt-tiny | Pronóstico P10/P50/P90 (se ejecuta localmente) |
| Smart Home Appliance Energy Prediction | https://huggingface.co/datasets/hoangbang/smart-home-energy-prediction | Columnas `date` y `Appliances` de la partición **train** |
| Ficha original (UCI) | https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction | `Appliances` = energía agregada en Wh por intervalo de 10 min |
| CFE · *Somos más que ahorro* | https://app.cfe.mx/Libros/LIBRO_Somos_mas_que_ahorro.pdf | Págs. 58 (aparatos electrónicos), 60–61 (aire acondicionado), 62 (iluminación) |
| CFE · *¡Y se hizo la luz!* | https://app.cfe.mx/Libros/LIBRO_se_hizo_la_luz.pdf | Págs. 110–111 (hábitos de ahorro y uso de aparatos) |

La primera ejecución descarga el modelo (~35 MB) y la partición train. El dataset se guarda en `data/train.csv`.

## Instalación

Requiere **Python 3.10 o superior** y conexión a internet la primera vez.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución

```bash
python main.py --controladas   # Pruebas C1–C6 (no necesitan descargar nada)
python main.py --historicas    # Pruebas H1–H3 con Chronos y el dataset real
python main.py --pruebas       # Todo: gráficas + C1–C6 + H1–H3
python main.py --interactivo --corte "2016-04-15 18:40"   # Pide los datos del aparato y diagnostica
python main.py --graficas      # Funciones de pertenencia y superficie Sugeno
python -m pytest -v            # 20 pruebas unitarias
```

Los registros de ejecución (`.txt`, `.json`, `.csv`) y las gráficas se guardan en `resultados/`.

---

## Diseño

### Entradas del sistema difuso

- **Exceso (%)** = máx(0, (P50 − referencia) ÷ referencia × 100)
- **Amplitud relativa (%)** = (P90 − P10) ÷ referencia × 100

Si no hay 144 lecturas consecutivas, el programa informa **historial insuficiente**. Si la referencia falta o vale cero, muestra el pronóstico y deja la **prioridad sin calcular**.

### Funciones de pertenencia

| Variable | Término | Función | Justificación |
|---|---|---|---|
| Exceso | bajo | trapecio(−∞, −∞, 10, 30) | Hasta 10 % es variación normal; deja de ser bajo en 30 % |
| | medio | triángulo(10, 40, 70) | Máximo en 40 %; se traslapa con bajo (10–30) y alto (50–70) |
| | alto | trapecio(50, 80, ∞, ∞) | Desde 80 % (C3) el exceso es claramente alto |
| Amplitud | estrecha | trapecio(−∞, −∞, 30, 60) | Banda menor a 30 % de la referencia: el modelo está seguro |
| | media | triángulo(30, 60, 100) | Máximo en 60 %, el ancho típico (C1, C2) |
| | amplia | trapecio(70, 100, ∞, ∞) | Desde 100 % (C3) la incertidumbre es tan grande como el consumo habitual |

Los hombros abiertos hacen que **toda entrada válida (≥ 0) active al menos una regla**, incluidos los extremos. Esto se comprueba en las pruebas unitarias.

![Funciones de pertenencia](resultados/funciones_pertenencia.png)

### Matriz de Sugeno (constantes de salida)

| exceso \ banda | estrecha | media | amplia |
|---|---|---|---|
| **bajo** | S1 = 5 | S2 = 15 | S3 = 30 |
| **medio** | S4 = 40 | S5 = 50 | S6 = 60 |
| **alto** | S7 = 75 | S8 = 85 | S9 = 95 |

- **El exceso marca el escalón principal.** Al pasar de bajo a medio y de medio a alto, la prioridad sube unos 35 puntos.
- **La banda sube la prioridad dentro de cada fila.** Una banda más amplia suma de 10 a 25 puntos. La razón: si el modelo está menos seguro, es más posible que el consumo real quede muy arriba del P50, y conviene revisar antes.
- **Escala de interpretación** (criterio del equipo): **baja < 35 ≤ media < 70 ≤ alta**. Con estos cortes, un exceso bajo nunca llega a "media" por sí solo, y un exceso alto siempre se clasifica como "alta".

![Superficie Sugeno](resultados/superficie_sugeno.png)

### Reglas de recomendación (CFE)

| Id | Equipo / hábito | Entradas | Antecedente | Acción | Fuente | Umbral del documento | Umbral del equipo |
|---|---|---|---|---|---|---|---|
| R1 | Aire acondicionado | aa_encendido, temp_termostato_c | AA encendido y termostato < 24 °C (**gradual**) | Subir el termostato a 24–26 °C | *Somos más que ahorro*, p. 60 | 24–26 °C óptimo; < 20 °C mayor trabajo | Rampa: 24 °C → 0, 20 °C → 1 |
| R2 | Aire acondicionado | aa_encendido, habitacion_ocupada | AA encendido y habitación desocupada | Apagarlo al salir | *Somos más que ahorro*, p. 61 | — | — |
| R3 | Aire acondicionado | dias_desde_limpieza_filtro | > 15 días sin limpiar el filtro | Limpiar el filtro | *Somos más que ahorro*, p. 61 | Cada 15 días | — |
| R4 | Aire acondicionado | horas_uso_aa | Uso > 8 h al día (**gradual**) | Moderar el uso (3–8 h) | *Somos más que ahorro*, p. 61 | 3 a 8 h | Rampa: 8 h → 0, 12 h → 1 |
| R5 | Iluminación | luces_encendidas, habitacion_ocupada | Luces encendidas y habitación vacía | Apagar las luces | *Somos más que ahorro*, p. 62 | — | — |
| R6 | Aparatos electrónicos | aparatos_en_espera | ≥ 1 aparato sin uso conectado (**gradual**) | Desconectar los aparatos | *Somos más que ahorro*, p. 58; *¡Y se hizo la luz!*, p. 111 | — | grado = n/3 (máx. 1) |
| R7 | Instalación | medidor_avanza_todo_apagado | El medidor avanza con todo desconectado | Reportar una posible fuga | *¡Y se hizo la luz!*, p. 110 | — | — |
| R8 | Refrigerador | distancia_refrigerador_cm | < 10 cm de la pared | Separarlo 10 cm | *¡Y se hizo la luz!*, p. 111 | 10 cm | — |

**Datos desconocidos.** Cada hecho puede tener un valor, ser `None` (el usuario no lo sabe) o no reportarse.
- Si un dato desconocido impide aplicar una regla, la regla queda **pendiente** y el programa dice qué debe confirmar el usuario.
- Si el aparato no se reportó, la regla no se evalúa.

**Orden de las recomendaciones.** Puntaje = grado de activación × impacto (criterio del equipo: el A/A y las fugas pesan más). Después van las pendientes.

**Atribución por aparato.** `Appliances` es un consumo agregado. Para atribuir el consumo a un aparato se necesitan mediciones por equipo, así que los hechos del aparato se piden por separado.

---

## Pruebas

### Pruebas controladas (`python main.py --controladas`)

| Caso | P10/P50/P90 | Ref. | Exceso / amplitud | Prioridad |
|---|---|---|---|---|
| C1 · Consumo habitual | 56/80/104 | 80 | 0 % / 60 % | 15.0 baja (S2) |
| C2 · Exceso | 96/120/144 | 80 | 50 % / 60 % | 50.0 media (S5); recomienda R1 (grado 0.75) y R3 |
| C3 · Exceso y banda amplia | 96/144/176 | 80 | 80 % / 100 % | 95.0 alta (S9) |
| C4 · Dato desconocido | 96/120/144 | 80 | 50 % / 60 % | 50.0 media; R1 queda pendiente: confirmar la temperatura del termostato |
| C5 · Sin referencia | 96/120/144 | — | — | Muestra el pronóstico; prioridad sin calcular |
| C6 · Traslape | 82/100/118 | 80 | 25 % / 45 % | 33.3 baja (S1, S2, S4, S5) |

### Pruebas históricas (`python main.py --historicas`)

| Caso | Última lectura | Lectura a pronosticar |
|---|---|---|
| H1 · Mañana | 15/02/2016 06:50 | 15/02/2016 07:00 |
| H2 · Mediodía | 15/03/2016 13:50 | 15/03/2016 14:00 |
| H3 · Tarde | 15/04/2016 18:40 | 15/04/2016 18:50 |

Para cada corte, el programa:
1. Verifica que haya 144 lecturas consecutivas y una lectura de la franja objetivo en cada uno de los 14 días previos. Si falta algo, toma el siguiente corte válido y registra el cambio.
2. Calcula P10/P50/P90, la referencia, las entradas difusas, la prioridad y su traza.
3. **Después** revela la lectura real y compara |P50 − real| con el error de usar la última lectura como pronóstico.

Los resultados quedan en `resultados/historicas.txt`, `.csv` y `.json`, y las gráficas en `resultados/H*_pronostico.png`.

### Resultados obtenidos

Se ejecutaron localmente con Python 3.14.7, chronos-forecasting 2.3.2 y torch 2.15.0. La partición train tiene 15,882 lecturas continuas (11/01/2016 17:00 – 30/04/2016 23:50) y no fue necesario mover ningún corte.

| Caso | P10 / P50 / P90 (Wh) | Habitual | Real | Exceso | Amplitud | Prioridad | Error Chronos | Error última lectura |
|---|---|---|---|---|---|---|---|---|
| H1 | 25.48 / 37.65 / 52.72 | 50 | 70 | 0 % | 54.5 % | 13.2 baja | 32.35 | 40.00 |
| H2 | 40.63 / 53.59 / 106.19 | 70 | 50 | 0 % | 93.7 % | 27.5 baja | 3.59 | 0.00 |
| H3 | 59.67 / 111.31 / 258.99 | 125 | 100 | 0 % | 159.5 % | 30.0 baja | 11.31 | 0.00 |

---

## Estructura

```text
├── main.py                    # Programa principal y casos de prueba
├── consumo/
│   ├── datos.py               # Dataset de Hugging Face, contexto de 144 lecturas, referencia, cortes válidos
│   ├── pronostico.py          # Chronos-Bolt Tiny (P10/P50/P90)
│   ├── difuso.py              # Sugeno orden 0: pertenencias, 9 reglas, mínimo y promedio ponderado
│   ├── recomendaciones.py     # Registro de reglas CFE, datos desconocidos y orden
│   ├── diagnostico.py         # Integra todo y genera los mensajes
│   └── graficas.py            # Pertenencias, superficie y pronósticos
├── tests/test_proyecto.py     # 20 pruebas unitarias
├── requirements.txt
└── resultados/                # Registros y gráficas generados
```
