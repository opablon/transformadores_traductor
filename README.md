# Implementación de Transformadores como Traductores (Inglés → Español)

**Materia:** Aprendizaje Automático Avanzado — Tecnicatura Universitaria en Inteligencia Artificial (UNAHUR)

Este repositorio implementa un modelo secuencia a secuencia (*Codificador–Decodificador*) basado en **Transformadores** en Python con TensorFlow / Keras para traducción automática **Inglés → Español**, partiendo de la implementación base `'a'` suministrada por la cátedra y contrastándola con la implementación `'p'`.

## Implementaciones Provistas (`'a'` y `'p'`)

Ambas implementaciones fueron provistas originalmente por la cátedra y se conservan con **intervención mínima** (`p/` permanece intacta y sobre `a/` solo se agregó la guarda `if __name__ == "__main__":` en `a2.py` y el ajuste dinámico del vocabulario con `len(...get_vocabulary())` en `a9.py`–`a11.py`), utilizando la base **`'a'`** para entrenar el traductor:

- **Implementación base `'a'` ([`a/`](a/), API Funcional de Keras):**
  - Construye el modelo Codificador–Decodificador con `tf.keras.Model` / `Sequential` (`a6.py`–`a8.py`): `num_layers = 4` bloques, `num_heads = 8`, `key_dim = 128`, `ff_dim = 512`, `seq_len = 20` y `dropout = 0.01`, delegando la atención en la capa nativa `tf.keras.layers.MultiHeadAttention` con propagación automática de `_keras_mask` y `use_causal_mask`.
  - Preprocesa el texto en Unicode `NFKC` conservando signos de apertura (`¿`, `¡`), tildes y `ñ` como tokens independientes (`a2.py`), adapta `TextVectorization` exclusivamente sobre el `70%` de entrenamiento (`a3a.py`) con dimensionamiento dinámico mediante `len(vectorizer.get_vocabulary())`, y entrena mediante `model.fit()` con `CustomSchedule`, `masked_loss` y `masked_accuracy` (`a9.py`–`a10.py`).
- **Implementación `'p'` ([`p/`](p/), Subclases POO de Keras desde cero):**
  - Hereda de `tf.keras.layers.Layer` y `tf.keras.Model` (`p4.py`–`p8.py`), implementando manualmente las ecuaciones matriciales en `AutoAtencion` y `MultiAutoAtencion` (`W_q`, `W_k`, `W_v`, `W_o` y `CambiarDimensionesTensor` sobre $h = 8$, $d = 512$, $d_k = 64$), así como `MascaraRelleno`, `MascaraCausal`, `Normalizacion` y `PMC`.
  - En `p4.py` define `EmbeddingPosicionales` (entrenable) y `PositionEmbeddingFixedWeights` (inicialización sinusoidal no entrenable utilizada en `Codificador` y `Decodificador`); normaliza a ASCII sin tildes ni puntuación (`p9.py`), construye el vocabulario con `Tokenizer` sobre el `90%` de entrenamiento (`p10.py`) y entrena a bajo nivel con `tf.GradientTape()` (`p11.py`).

---

## Organización del Repositorio

```text
tp_3_proyecto/
├── README.md                           # Documentación general, instalación y guía de uso
├── pyproject.toml                      # Definición del proyecto y dependencias
├── .gitignore                          # Exclusión de entornos, datasets, modelos y gráficos
├── configuracion.yaml                  # Hiperparámetros centralizados de entrenamiento
├── entrenar.py                         # Script limpio de entrenamiento apoyado en los módulos de 'a/'
├── TP3_Transformadores_Traductor.ipynb # Notebook interactivo de EDA, curvas, evolución e inferencia
├── a/                                  # Implementación base 'a' provista por la cátedra (a2.py a a11.py)
└── p/                                  # Implementación 'p' provista por la cátedra (p4.py a p12.py)
```

*(Nota: los archivos bi-texto del corpus `a/spa-completo.txt` y los modelos entrenados `checkpoints/*.keras` están excluidos del control de versiones mediante `.gitignore`).*

---

## Instalación y Preparación del Entorno

Requisitos: **Python 3.10 a 3.12**. Si el equipo dispone de GPU NVIDIA compatible con CUDA, TensorFlow la detectará automáticamente.

```bash
cd tp_3_proyecto

# 1. Crear y activar entorno virtual
python3 -m venv .venv
source .venv/bin/activate

# 2. Instalar dependencias del proyecto
pip install --upgrade pip
pip install -e .
```

Colocar el archivo bi-texto tabulado Inglés–Español (proveniente de [Tatoeba / Anki `spa-eng.zip`](https://www.manythings.org/anki/)) en `a/spa-completo.txt` (o ajustar `ruta_corpus` en `configuracion.yaml`).

---

## Ejecución del Entrenamiento

```bash
# Entrenar con los parámetros de configuracion.yaml (corpus completo, vocabulario completo, 80 épocas)
python entrenar.py

# Sobrescribir parámetros puntuales por consola
python entrenar.py --corpus a/spa-completo.txt --epocas 80 --frecuencia_checkpoint 5

# Forzar reinicio desde la época 1 ignorando respaldos previos
python entrenar.py --reiniciar
```

Durante el entrenamiento se guardan automáticamente en `checkpoints/`:
- `vectorize.pickle`: partición reproducible (`70%` train / `15%` val / `15%` test) y capas `TextVectorization` adaptadas.
- `mejor_modelo.keras` y `ultimo_modelo.keras`: mejor estado según `val_loss` mínimo y último estado alcanzado.
- `traductor_epoca_XXX.keras`: respaldos periódicos del modelo para analizar distintos momentos del aprendizaje.
- `historial_entrenamiento.json` y `evolucion_validacion.json`: métricas por época y traducciones sobre validación.

---

## Jupyter Notebook (`TP3_Transformadores_Traductor.ipynb`)

```bash
jupyter notebook TP3_Transformadores_Traductor.ipynb
```

El notebook permite ejecutar de forma interactiva:
1. **Configuración de hardware (GPU/CPU) y carga de particiones y vectorizadores.**
2. **Análisis Exploratorio de Datos (EDA):** métricas y gráficos de frecuencias y longitudes pre-split y post-split (`train` / `val` / `test`).
3. **Curvas de aprendizaje:** evolución de `loss` / `val_loss`, `masked_accuracy` / `val_masked_accuracy` y tasa de aprendizaje (`CustomSchedule`) por épocas.
4. **Carga del modelo entrenado y evaluación cuantitativa** sobre los conjuntos independientes de validación y prueba (`test`).
5. **Evolución de traducciones en distintos momentos del aprendizaje** (épocas `1`, `5`, `15`, `30` y `80`) sobre tokens y frases cortas, medianas y largas dentro y fuera de entrenamiento.
6. **Prueba interactiva rápida** con frases personalizadas e inspección de las **Top-5 candidatas (`softmax`)** paso a paso.
7. **Banco categorizado de palabras y frases sugeridas** (puntuación `¿?`/`¡!`, preguntas, pronombres y desambiguación contextual de palabras polisémicas).
8. **Diagnóstico de fallos:** análisis de palabras fuera de vocabulario (`OOV`) / baja frecuencia (`frecuencia = 1`) frente al límite `seq_length > 20`.
